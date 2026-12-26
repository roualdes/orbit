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
#include <vector>

namespace orbit {

// What the segment boundaries are apogees of.
//
// radial:    f(q) = |q - mu|^2 / 2 in the whitened coordinates, with mu the
//            warmup's frozen mean. The derivative along the path,
//            r . (q - mu), weights each direction by its amplitude, so the
//            segments follow the slow directions, as NUTS's distance from
//            the start does.
// potential: f(q) = U(q) = -log pi(q), the Apogee to Apogee Path Sampler
//            (Sherlock, Urbas and Ludkin 2023). The derivative -r . g weights
//            each direction by its curvature, so under residual anisotropy
//            the segments follow the fast directions.
enum class ApogeeAnchor { radial, potential };

// How the next state is chosen within the window. The window's states are
// in time order with weights w_i proportional to exp(-H_i) and CDF F. From
// the current state i, u = F_{i-1} + V w_i with V ~ U(0, 1), then
//   multinomial: u' ~ U(0, 1), independent of u;
//   antithetic:  u' = 1 - u, the limit of ordered overrelaxation;
//   shift:       u' = u + c mod 1, with c ~ U(shift_min, 1 - shift_min);
// and the next state is the one whose CDF interval holds u'. Each map
// preserves Lebesgue measure on (state, u) and is its own inverse in
// distribution, so the move is reversible with respect to w. shift is the
// default: a segment runs between apogees of f, and the antithetic move
// reflects the state across it, roughly about the perigee, so f barely
// changes; with the radial anchor the radius is then left to the momentum
// refresh alone, and sd ESS suffers.
enum class WindowMove { multinomial, antithetic, shift };

// The radial anchor during warmup. Sampling always uses the mean of the
// last metric window (StanWarmup::mean()), frozen.
//   metric_mean: StanWarmup::mean() throughout: zero until the first metric
//                update, then the mean of the latest metric window.
//   tracking:    the mean of the draws so far in the current warmup window
//                (initial buffer, each metric window, terminal buffer),
//                reset completely at each window boundary; until a window's
//                first draw, the current state.
enum class WarmupAnchor { metric_mean, tracking };

struct ApogeeOptions {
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
  // Segments in the window besides the current one.
  std::size_t segments = 0;
  ApogeeAnchor anchor = ApogeeAnchor::radial;
  WarmupAnchor warmup_anchor = WarmupAnchor::tracking;
  WindowMove move = WindowMove::shift;
  // shift only: c ~ U(shift_min, 1 - shift_min), 0 <= shift_min < 1/2.
  double shift_min = 0.25;
  // A window of at least max_length states is replaced by a sub-window of
  // exactly max_length states (see ApogeeWindow).
  std::size_t max_length = 2'048;
  // The cap on apogee windows during the metric windows of warmup (0:
  // max_length). Leapfrog energy error grows with the energy, so far from
  // the bulk dual averaging shrinks the step size, windows (about
  // 1 / stepsize steps) reach the cap, and each transition costs about
  // 2 * cap. A lower warmup cap buys more momentum refreshes, the only way
  // the energy can change, per gradient. The terminal buffer uses
  // max_length, as sampling does.
  std::size_t warmup_max_length = 256;
  // Warmup starts with Stan's NUTS transitions (nuts.hpp) and switches to
  // apogee windows at the first metric-window close at which at least
  // nuts_switch_fraction of that window's trees took more than
  // nuts_switch_length leapfrog steps (a tree at max_tree_depth counts).
  // Trees of the initial buffer are not counted. NUTS stops early whenever
  // the metric is poor, which apogee windows do not, so it is the cheaper
  // warmup unless its trees are long. 0 disables the NUTS phase. The
  // terminal buffer always runs apogee windows exactly as sampling does
  // (frozen anchor, max_length), so the final step size is tuned for the
  // sampling kernel.
  std::size_t nuts_switch_length = 128;
  double nuts_switch_fraction = 0.5;
  std::size_t max_tree_depth = 10;
  // A wall ends the orbit between consecutive states whose energies differ
  // by more than this, or before a nonfinite state.
  double max_delta_H = 1'000.0;
};

// Orbit-window HMC. Each transition draws a momentum, which fixes the
// leapfrog orbit through the current state. The orbit is cut into segments
// at the apogees of f (see ApogeeAnchor): a boundary lies between
// consecutive states a, b (in time order) when s_a > 0 >= s_b, with
// s = r . grad f along the path. The boundaries are a property of the orbit
// alone, the same from every one of its states, as the centre of
// klhr's kl_step_ is the same from either end of its line. The window is
// the current segment plus `segments` more, of which a number uniform on
// {0, ..., segments} lie ahead and the rest behind, so every state of the
// window chooses that window with the same probability. The next state is
// chosen within the window by a move reversible with respect to exp(-H)
// (see WindowMove), so no Metropolis-Hastings correction remains. The cost
// is the window plus one leapfrog step past each end; there is no doubling
// and no U-turn check.
//
// Walls. The orbit ends at a wall: before a nonfinite state, or between
// consecutive states whose energies differ by more than max_delta_H. Both
// are properties of the orbit. A wall ends a segment like a boundary, but no
// segment lies beyond it, so a window that would need one is invalid and
// leaves the state unchanged.
//
// Long windows. Let W be the window, cut short at walls. If W has at least
// max_length = M states, the transition instead draws a sub-window W' of
// exactly M states containing the current state, at an offset uniform on
// {0, ..., M - 1}, and moves within W' if W' lies inside W (no final
// boundary or wall inside W'), else stays. Every state of W' sees the same
// W, hence the same test |W| >= M, and draws W' with probability 1 / M, so
// the kernel stays reversible; NUTS likewise still moves at its maximum tree
// depth. The test |W| >= M is settled within M - 1 states in each
// direction from any state of W, so a transition costs at most about 2 M
// leapfrog steps.
//
// During warmup the radial anchor follows the chain (see WarmupAnchor): exact
// reversibility is not needed there, since the step size and metric change
// between transitions anyway. It is frozen once sampling starts.
//
// Coordinates are whitened by the diagonal metric: q = theta / s with s the
// square root of the metric variance, momentum r ~ N(0, I). Warmup is Stan's
// (StanWarmup), as for orbit::Stan. The adaptation statistic
// is the mean over the states of the window used (other than the current
// one) of min(1, exp(H0 - H_i)), as NUTS uses over its tree. A transition
// that stays because its window is invalid or its sub-window falls outside
// the window counts the mean over every state integrated, a state past a
// wall counting 0, as NUTS counts a divergent tree.
class ApogeeWindow {
public:
  std::size_t nfev_ = 0;
  double acceptance_rate_ = 0.0;
  double log_density_ = -std::numeric_limits<double>::infinity();

  double accept_stat_ = 0.0;
  bool accepted_ = false;
  bool divergent_ = false;             // a wall was met
  bool too_long_ = false;              // the window had at least M states
  std::size_t trajectory_length_ = 0;  // states in the window used
  std::size_t n_leapfrog_ = 0;
  std::size_t tree_depth_ = 0;         // NUTS transitions only
  double energy_ = std::numeric_limits<double>::infinity();

  ApogeeWindow(std::string stan_file, std::string json_file,
               const ApogeeOptions& options = ApogeeOptions{}) :
    opts_(normalized_options_(options)),
    bsm_(std::move(stan_file), std::move(json_file)),
    rng_(opts_.seed),
    std_uniform_(0.0, 1.0),
    std_normal_(0.0, 1.0),
    warmup_(opts_, bsm_.dim(), "ApogeeWindow") {

    if (dim() <= 0) {
      throw std::invalid_argument(
        "ApogeeWindow: requires a positive unconstrained dimension");
    }

    // Random inits, retried up to 100 times as Stan does (orbit::Stan): an
    // ODE model can fail to evaluate at a draw from uniform(-2, 2) on the
    // unconstrained scale. The first attempt consumes the RNG as before.
    grad_ = Eigen::VectorXd::Zero(dim());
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
        "ApogeeWindow: no finite initial position, density, and gradient "
        "in 100 attempts");
    }

    nuts_phase_ = opts_.nuts_switch_length > 0;
    find_good_initial_stepsize(warmup_.stepsize());
  }

  Eigen::Index dim() const { return bsm_.dim(); }
  std::uint64_t seed() const { return opts_.seed; }
  double stepsize() const { return warmup_.stepsize(); }
  Eigen::VectorXd variance() const { return warmup_.variance(); }
  // The radial anchor the next transition will use.
  const Eigen::VectorXd& anchor_mean() const { return anchor_for_(draw_ + 1); }
  const StanWarmup& warmup() const { return warmup_; }
  double accept_stat() const { return accept_stat_; }
  bool accepted() const { return accepted_; }
  bool divergent() const { return divergent_; }
  bool too_long() const { return too_long_; }
  std::size_t trajectory_length() const { return trajectory_length_; }
  std::size_t n_leapfrog() const { return n_leapfrog_; }
  double energy() const { return energy_; }
  std::size_t tree_depth() const { return tree_depth_; }
  // Whether the last transition was a NUTS transition, and the draw after
  // which warmup switched from NUTS to apogee windows (0: not yet, or no
  // NUTS phase).
  bool used_nuts() const { return used_nuts_; }
  std::size_t switched_after() const { return switched_after_; }

  Eigen::VectorXd draw() {
    ++draw_;
    transition_();

    const double delta = accept_stat_ - acceptance_rate_;
    acceptance_rate_ += delta / static_cast<double>(draw_);

    warmup_.adapt(draw_, accept_stat_, theta_,
                  [this](const double e) { return trial_delta_H_(e); });
    track_nuts_switch_();
    track_anchor_();
    return bsm_.param_constrain(theta_);
  }

  double find_good_initial_stepsize(double initial = 1.0) {
    return warmup_.find_good_initial_stepsize(
      initial, [this](const double e) { return trial_delta_H_(e); });
  }

private:
  using PhasePoint = detail::PhasePoint;

  // The search in one direction from the current state: the states found,
  // in the order integrated (excluding the current state and the state past
  // the end), and where the search stands.
  struct Direction {
    int sign = 1;
    std::size_t target = 1;  // boundaries that end the window this way
    Eigen::MatrixXd position;
    Eigen::MatrixXd gradient;
    std::vector<double> log_density;
    std::vector<double> energy;
    std::size_t size = 0;
    PhasePoint last;         // last state integrated and kept
    double s_last = 0.0;
    double H_last = 0.0;
    std::size_t found = 0;   // boundaries crossed so far
    bool ended = false;      // the end of the window this way was found
    bool valid = true;       // ... at a boundary, or at a wall that ends
                             // the last segment needed

    void reset(const int sgn, const std::size_t tgt, const PhasePoint& z0,
               const double s0, const double H0) {
      sign = sgn;
      target = tgt;
      size = 0;
      log_density.clear();
      energy.clear();
      last = z0;
      s_last = s0;
      H_last = H0;
      found = 0;
      ended = false;
      valid = true;
    }

    void push(const PhasePoint& z, const double H, const double s) {
      const Eigen::Index n = static_cast<Eigen::Index>(size);
      if (n >= position.cols()) {
        const Eigen::Index cols = std::max<Eigen::Index>(64, 2 * position.cols());
        position.conservativeResize(z.position.size(), cols);
        gradient.conservativeResize(z.position.size(), cols);
      }
      position.col(n) = z.position;
      gradient.col(n) = z.gradient;
      log_density.push_back(z.log_density);
      energy.push_back(H);
      ++size;
      last = z;
      s_last = s;
      H_last = H;
    }
  };

  ApogeeOptions opts_;
  mcmcpp::bsmodel bsm_;
  mcmcpp::rng rng_;
  std::uniform_real_distribution<double> std_uniform_;
  std::normal_distribution<double> std_normal_;
  StanWarmup warmup_;

  Eigen::VectorXd theta_;
  Eigen::VectorXd grad_;
  std::size_t draw_ = 0;
  Eigen::VectorXd tracked_;        // WarmupAnchor::tracking: window mean
  std::size_t tracked_count_ = 0;  // draws in the current warmup window
  std::size_t updates_seen_ = 0;   // metric updates already acted on
  std::size_t walls_ = 0;  // wall states met this transition
  bool nuts_phase_ = false;        // warmup is still running NUTS
  bool used_nuts_ = false;
  std::size_t switched_after_ = 0;
  std::size_t window_trees_ = 0;   // NUTS trees in this metric window
  std::size_t window_long_ = 0;    // ... longer than nuts_switch_length
  std::size_t switch_updates_seen_ = 0;
  Direction forward_, backward_;

  static std::uint64_t random_seed_() {
    std::random_device rd;
    const std::uint64_t r1 = rd();
    const std::uint64_t r2 = rd();
    const std::uint64_t seed = (r1 << 32) ^ r2;
    return seed == 0 ? 1 : seed;
  }

  static ApogeeOptions normalized_options_(ApogeeOptions options) {
    if (options.seed == 0) {
      options.seed = random_seed_();
    }
    detail::normalize_warmup_options(options);
    options.max_length = std::max<std::size_t>(2, options.max_length);
    if (options.warmup_max_length == 1) {
      options.warmup_max_length = 2;
    }
    if (!(options.shift_min >= 0.0 && options.shift_min < 0.5)) {
      throw std::invalid_argument("ApogeeWindow: need 0 <= shift_min < 1/2");
    }
    if (!(options.max_delta_H > 0.0) || !std::isfinite(options.max_delta_H)) {
      options.max_delta_H = 1'000.0;
    }
    options.max_tree_depth = std::max<std::size_t>(1, options.max_tree_depth);
    if (!(options.nuts_switch_fraction >= 0.0) ||
        !(options.nuts_switch_fraction <= 1.0)) {
      throw std::invalid_argument(
        "ApogeeWindow: need 0 <= nuts_switch_fraction <= 1");
    }
    return options;
  }

  static double hamiltonian_(const PhasePoint& z) {
    return detail::hamiltonian(z);
  }

  // Derivative of f along the path, up to a positive factor.
  double signal_(const PhasePoint& z, const Eigen::VectorXd& s,
                 const Eigen::VectorXd& mu) const {
    if (opts_.anchor == ApogeeAnchor::radial) {
      return z.momentum.dot((z.position - mu).cwiseQuotient(s));
    }
    return -z.momentum.dot(z.gradient.cwiseProduct(s));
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

  bool leapfrog_(PhasePoint& z, const Eigen::VectorXd& scaled_stepsize) {
    z.momentum += 0.5 * scaled_stepsize.cwiseProduct(z.gradient);
    z.position += scaled_stepsize.cwiseProduct(z.momentum);
    if (!z.position.allFinite() || !z.momentum.allFinite() ||
        !evaluate_(z.position, z.log_density, z.gradient)) {
      return false;
    }
    z.momentum += 0.5 * scaled_stepsize.cwiseProduct(z.gradient);
    return z.momentum.allFinite();
  }

  // Integrate one direction until it holds `limit` states (returns true)
  // or its end is found first (returns false; see d.ended, d.valid).
  bool advance_(Direction& d, const std::size_t limit,
                const Eigen::VectorXd& scaled_stepsize,
                const Eigen::VectorXd& s, const Eigen::VectorXd& mu) {
    while (true) {
      if (d.size >= limit) {
        return true;
      }
      if (d.ended) {
        return false;
      }
      PhasePoint z = d.last;
      ++n_leapfrog_;
      const bool ok =
        leapfrog_(z, static_cast<double>(d.sign) * scaled_stepsize);
      const double H = ok ? hamiltonian_(z) :
        std::numeric_limits<double>::quiet_NaN();
      const double sig = ok ? signal_(z, s, mu) :
        std::numeric_limits<double>::quiet_NaN();
      if (!std::isfinite(H) || !std::isfinite(sig) ||
          std::abs(H - d.H_last) > opts_.max_delta_H) {
        // A wall: it ends the last segment needed, or the window is invalid.
        divergent_ = true;
        ++walls_;
        d.ended = true;
        d.valid = d.found + 1 == d.target;
        continue;
      }
      // In time order the earlier state comes first: forward, the last
      // state kept; backward, this one.
      const bool boundary = d.sign > 0 ? (d.s_last > 0.0 && !(sig > 0.0))
                                       : (sig > 0.0 && !(d.s_last > 0.0));
      if (boundary && ++d.found == d.target) {
        d.ended = true;
        d.valid = true;
        continue;
      }
      d.push(z, H, sig);
    }
  }

  // Mean of min(1, exp(H0 - H)) over the first nf forward and nb backward
  // states and `zeros` more states that count 0.
  double mean_accept_(const double H0, const std::size_t nf,
                      const std::size_t nb,
                      const std::size_t zeros = 0) const {
    double sum = 0.0;
    for (std::size_t i = 0; i < nf; ++i) {
      sum += std::min(1.0, std::exp(H0 - forward_.energy[i]));
    }
    for (std::size_t i = 0; i < nb; ++i) {
      sum += std::min(1.0, std::exp(H0 - backward_.energy[i]));
    }
    const std::size_t n = nf + nb + zeros;
    return n > 0 ? sum / static_cast<double>(n) : 0.0;
  }

  // Stan's NUTS transition, during the warmup's NUTS phase.
  void nuts_transition_() {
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

    used_nuts_ = true;
    n_leapfrog_ = result.n_leapfrog;
    tree_depth_ = result.tree_depth;
    divergent_ = result.divergent;
    accept_stat_ = result.accept_stat;
    too_long_ = false;
    trajectory_length_ = result.n_leapfrog;
    accepted_ = !(z.position.array() == theta_.array()).all();
    energy_ = hamiltonian_(z);
    theta_ = std::move(z.position);
    grad_ = std::move(z.gradient);
    log_density_ = z.log_density;
  }

  void transition_() {
    if (nuts_phase_ && draw_ <= warmup_.metric_end()) {
      nuts_transition_();
      return;
    }
    used_nuts_ = false;
    tree_depth_ = 0;
    const Eigen::VectorXd& s = warmup_.sqrt_variance();
    // A copy: during warmup the anchor may be the current state itself.
    const Eigen::VectorXd mu = anchor_for_(draw_);
    const Eigen::VectorXd scaled_stepsize = warmup_.stepsize() * s;
    // The warmup cap applies through the metric windows; the terminal
    // buffer and sampling use max_length.
    const std::size_t M =
      draw_ <= warmup_.metric_end() && opts_.warmup_max_length > 0
        ? opts_.warmup_max_length : opts_.max_length;

    PhasePoint z0{
      .position = theta_,
      .momentum = normal_rng_(dim()),
      .gradient = grad_,
      .log_density = log_density_,
    };
    const double H0 = hamiltonian_(z0);
    const double s0 = signal_(z0, s, mu);

    const std::size_t K = opts_.segments;
    const std::size_t ahead =
      std::uniform_int_distribution<std::size_t>(0, K)(rng_);
    const std::size_t behind = K - ahead;

    n_leapfrog_ = 0;
    walls_ = 0;
    accept_stat_ = 0.0;
    accepted_ = false;
    divergent_ = false;
    too_long_ = false;
    trajectory_length_ = 0;
    energy_ = H0;
    if (!scaled_stepsize.allFinite() || !std::isfinite(H0) ||
        !std::isfinite(s0)) {
      divergent_ = true;
      return;
    }

    forward_.reset(+1, ahead + 1, z0, s0, H0);
    backward_.reset(-1, behind + 1, z0, s0, H0);

    // Is |W| >= M? Forward first, then backward with what is left.
    bool long_window = advance_(forward_, M - 1, scaled_stepsize, s, mu);
    if (!long_window) {
      long_window = advance_(backward_, M - 1 - forward_.size,
                             scaled_stepsize, s, mu);
    }

    std::size_t nf = forward_.size;
    std::size_t nb = backward_.size;
    if (!long_window) {
      if (!forward_.valid || !backward_.valid) {
        // Needs a segment beyond a wall.
        accept_stat_ =
          mean_accept_(H0, forward_.size, backward_.size, walls_);
        return;
      }
    } else {
      too_long_ = true;
      const std::size_t offset =
        std::uniform_int_distribution<std::size_t>(0, M - 1)(rng_);
      nf = M - 1 - offset;
      nb = offset;
      // The sub-window lies inside W iff neither end of W falls within it.
      const bool inside =
        advance_(forward_, nf, scaled_stepsize, s, mu) &&
        advance_(backward_, nb, scaled_stepsize, s, mu);
      if (!inside) {
        accept_stat_ =
          mean_accept_(H0, forward_.size, backward_.size, walls_);
        return;
      }
    }

    // The window in time order: nb backward states reversed, the current
    // state, then nf forward states. Index i0 is the current state.
    const std::size_t n = nb + 1 + nf;
    const std::size_t i0 = nb;
    trajectory_length_ = n;
    auto energy_at = [&](const std::size_t i) {
      if (i < nb) {
        return backward_.energy[nb - 1 - i];
      }
      return i == i0 ? H0 : forward_.energy[i - i0 - 1];
    };

    double H_min = H0;
    for (std::size_t i = 0; i < n; ++i) {
      H_min = std::min(H_min, energy_at(i));
    }
    std::vector<double> cdf(n);
    double total = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      total += std::exp(H_min - energy_at(i));
      cdf[i] = total;
    }
    for (double& c : cdf) {
      c /= total;
    }
    cdf.back() = 1.0;
    accept_stat_ = mean_accept_(H0, nf, nb);

    const double lower = i0 == 0 ? 0.0 : cdf[i0 - 1];
    const double u = lower + std_uniform_(rng_) * (cdf[i0] - lower);
    double u_next = 0.0;
    switch (opts_.move) {
      case WindowMove::multinomial:
        u_next = std_uniform_(rng_);
        break;
      case WindowMove::antithetic:
        u_next = 1.0 - u;
        break;
      case WindowMove::shift: {
        const double c = opts_.shift_min +
          (1.0 - 2.0 * opts_.shift_min) * std_uniform_(rng_);
        u_next = u + c;
        if (u_next >= 1.0) {
          u_next -= 1.0;
        }
        break;
      }
    }
    std::size_t k = static_cast<std::size_t>(
      std::upper_bound(cdf.begin(), cdf.end(), u_next) - cdf.begin());
    k = std::min(k, n - 1);

    accepted_ = k != i0;
    if (!accepted_) {
      return;
    }
    const Direction& d = k < i0 ? backward_ : forward_;
    const Eigen::Index j = static_cast<Eigen::Index>(
      k < i0 ? nb - 1 - k : k - i0 - 1);
    theta_ = d.position.col(j);
    grad_ = d.gradient.col(j);
    log_density_ = d.log_density[static_cast<std::size_t>(j)];
    energy_ = d.energy[static_cast<std::size_t>(j)];
  }

  // The anchor for draw number k (1-based). The terminal buffer already uses
  // the frozen sampling anchor.
  const Eigen::VectorXd& anchor_for_(const std::size_t k) const {
    if (opts_.warmup_anchor == WarmupAnchor::tracking &&
        k <= warmup_.metric_end()) {
      return tracked_count_ > 0 ? tracked_ : theta_;
    }
    return warmup_.mean();
  }

  // After draw number draw_: count its tree if it was a NUTS transition in a
  // metric window, and at a metric-window close decide whether to switch to
  // apogee windows. The last close (metric_end) needs no decision: the
  // terminal buffer runs apogee windows either way.
  void track_nuts_switch_() {
    if (!nuts_phase_ || draw_ > warmup_.metric_end()) {
      return;
    }
    if (used_nuts_ && draw_ > warmup_.metric_start()) {
      ++window_trees_;
      if (n_leapfrog_ > opts_.nuts_switch_length ||
          tree_depth_ >= opts_.max_tree_depth) {
        ++window_long_;
      }
    }
    const auto& updates = warmup_.metric_updates();
    if (updates.size() == switch_updates_seen_) {
      return;
    }
    switch_updates_seen_ = updates.size();
    if (window_trees_ > 0 && draw_ < warmup_.metric_end() &&
        static_cast<double>(window_long_) >=
          opts_.nuts_switch_fraction * static_cast<double>(window_trees_)) {
      nuts_phase_ = false;
      switched_after_ = draw_;
    }
    window_trees_ = 0;
    window_long_ = 0;
  }

  // After draw number draw_: add it to the current window's mean, then
  // reset if a warmup window has just closed.
  void track_anchor_() {
    if (opts_.warmup_anchor != WarmupAnchor::tracking || draw_ > opts_.warmup) {
      return;
    }
    ++tracked_count_;
    if (tracked_count_ == 1) {
      tracked_ = theta_;
    } else {
      tracked_ += (theta_ - tracked_) / static_cast<double>(tracked_count_);
    }
    const auto& updates = warmup_.metric_updates();
    const bool metric_closed = updates.size() > updates_seen_;
    updates_seen_ = updates.size();
    if (metric_closed || draw_ == warmup_.metric_start()) {
      tracked_count_ = 0;
    }
  }

  double trial_delta_H_(const double epsilon) {
    PhasePoint trial{
      .position = theta_,
      .momentum = normal_rng_(dim()),
      .gradient = grad_,
      .log_density = log_density_,
    };
    const double H0 = hamiltonian_(trial);
    const Eigen::VectorXd scaled_stepsize = epsilon * warmup_.sqrt_variance();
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

  Eigen::VectorXd normal_rng_(const Eigen::Index D) {
    Eigen::VectorXd out(D);
    std::generate(
      out.data(), out.data() + D, [&]() { return std_normal_(rng_); });
    return out;
  }
};

} // namespace orbit
