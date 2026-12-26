#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

namespace orbit {
namespace detail {

// A point in phase space, in the sampler's whitened coordinates.
struct PhasePoint {
  Eigen::VectorXd position;
  Eigen::VectorXd momentum;
  Eigen::VectorXd gradient;
  double log_density = -std::numeric_limits<double>::infinity();
};

inline double hamiltonian(const PhasePoint& z) {
  return -z.log_density + 0.5 * z.momentum.squaredNorm();
}

inline double log_sum_exp(const double a, const double b) {
  if (a == -std::numeric_limits<double>::infinity()) {
    return b;
  }
  if (b == -std::numeric_limits<double>::infinity()) {
    return a;
  }
  if (a == std::numeric_limits<double>::infinity() ||
      b == std::numeric_limits<double>::infinity()) {
    return std::numeric_limits<double>::infinity();
  }
  const double maximum = std::max(a, b);
  return maximum + std::log1p(std::exp(std::min(a, b) - maximum));
}

struct NutsResult {
  std::size_t n_leapfrog = 0;
  std::size_t tree_depth = 0;
  double accept_stat = 0.0;
  bool divergent = false;
};

// Stan's multinomial NUTS transition (stan-dev/stan's base_nuts): trees
// doubled in a uniformly random direction, biased progressive sampling
// between subtrees, the U-turn criterion with Stan's two extra checks across
// each merge, and divergence when H rises more than max_delta_H above its
// starting value. Shared by orbit::Stan and orbit::ApogeeWindow (whose warmup
// can run it) so that both run the same NUTS.
//
// leapfrog(z, scaled_stepsize) takes one step in place and returns whether
// it stayed finite; uniform() returns a U(0, 1) draw. The caller draws the
// momentum; random numbers are consumed in Stan's order.
template <typename Leapfrog, typename Uniform>
class NutsTransition {
public:
  NutsTransition(Leapfrog& leapfrog, Uniform& uniform,
                 const std::size_t max_tree_depth, const double max_delta_H) :
    leapfrog_(leapfrog),
    uniform_(uniform),
    max_tree_depth_(max_tree_depth),
    max_delta_H_(max_delta_H) {}

  // z: the current state with fresh momentum; on return, the next state.
  NutsResult operator()(PhasePoint& z,
                        const Eigen::VectorXd& scaled_stepsize) {
    PhasePoint z_fwd = z;
    PhasePoint z_bck = z;
    PhasePoint z_sample = z;
    PhasePoint z_propose = z;

    Eigen::VectorXd p_fwd_fwd = z.momentum;
    Eigen::VectorXd p_sharp_fwd_fwd = z.momentum;
    Eigen::VectorXd p_fwd_bck = z.momentum;
    Eigen::VectorXd p_sharp_fwd_bck = z.momentum;
    Eigen::VectorXd p_bck_fwd = z.momentum;
    Eigen::VectorXd p_sharp_bck_fwd = z.momentum;
    Eigen::VectorXd p_bck_bck = z.momentum;
    Eigen::VectorXd p_sharp_bck_bck = z.momentum;
    Eigen::VectorXd rho = z.momentum;

    const double H0 = hamiltonian(z);
    double log_sum_weight = 0.0;
    double sum_metro_prob = 0.0;
    std::size_t n_leapfrog = 0;
    std::size_t tree_depth = 0;

    divergent_ = false;

    while (tree_depth < max_tree_depth_) {
      Eigen::VectorXd rho_fwd = Eigen::VectorXd::Zero(rho.size());
      Eigen::VectorXd rho_bck = Eigen::VectorXd::Zero(rho.size());
      bool valid_subtree = false;
      double log_sum_weight_subtree =
        -std::numeric_limits<double>::infinity();

      if (uniform_() > 0.5) {
        z = z_fwd;
        rho_bck = rho;
        p_bck_fwd = p_fwd_fwd;
        p_sharp_bck_fwd = p_sharp_fwd_fwd;

        valid_subtree = build_tree_(
          tree_depth, z, z_propose,
          p_sharp_fwd_bck, p_sharp_fwd_fwd,
          rho_fwd, p_fwd_bck, p_fwd_fwd,
          scaled_stepsize, H0, n_leapfrog,
          log_sum_weight_subtree, sum_metro_prob);
        z_fwd = z;
      } else {
        z = z_bck;
        rho_fwd = rho;
        p_fwd_bck = p_bck_bck;
        p_sharp_fwd_bck = p_sharp_bck_bck;

        valid_subtree = build_tree_(
          tree_depth, z, z_propose,
          p_sharp_bck_fwd, p_sharp_bck_bck,
          rho_bck, p_bck_fwd, p_bck_bck,
          -scaled_stepsize, H0, n_leapfrog,
          log_sum_weight_subtree, sum_metro_prob);
        z_bck = z;
      }

      if (!valid_subtree) {
        break;
      }

      ++tree_depth;
      if (log_sum_weight_subtree > log_sum_weight) {
        z_sample = z_propose;
      } else {
        const double probability =
          std::exp(log_sum_weight_subtree - log_sum_weight);
        if (uniform_() < probability) {
          z_sample = z_propose;
        }
      }
      log_sum_weight = log_sum_exp(log_sum_weight, log_sum_weight_subtree);

      rho = rho_bck + rho_fwd;
      bool persist_criterion =
        compute_criterion_(p_sharp_bck_bck, p_sharp_fwd_fwd, rho);
      Eigen::VectorXd rho_extended = rho_bck + p_fwd_bck;
      persist_criterion &= compute_criterion_(
        p_sharp_bck_bck, p_sharp_fwd_bck, rho_extended);
      rho_extended = rho_fwd + p_bck_fwd;
      persist_criterion &= compute_criterion_(
        p_sharp_bck_fwd, p_sharp_fwd_fwd, rho_extended);
      if (!persist_criterion) {
        break;
      }
    }

    NutsResult result;
    result.n_leapfrog = n_leapfrog;
    result.tree_depth = tree_depth;
    result.divergent = divergent_;
    result.accept_stat = n_leapfrog > 0 ?
      sum_metro_prob / static_cast<double>(n_leapfrog) : 0.0;
    if (!std::isfinite(result.accept_stat)) {
      result.accept_stat = 0.0;
    }
    result.accept_stat = std::clamp(result.accept_stat, 0.0, 1.0);

    z = std::move(z_sample);
    return result;
  }

private:
  Leapfrog& leapfrog_;
  Uniform& uniform_;
  std::size_t max_tree_depth_;
  double max_delta_H_;
  bool divergent_ = false;

  static bool compute_criterion_(const Eigen::VectorXd& p_sharp_minus,
                                 const Eigen::VectorXd& p_sharp_plus,
                                 const Eigen::VectorXd& rho) {
    return p_sharp_plus.dot(rho) > 0.0 &&
      p_sharp_minus.dot(rho) > 0.0;
  }

  bool build_tree_(const std::size_t depth,
                   PhasePoint& z,
                   PhasePoint& z_propose,
                   Eigen::VectorXd& p_sharp_beg,
                   Eigen::VectorXd& p_sharp_end,
                   Eigen::VectorXd& rho,
                   Eigen::VectorXd& p_beg,
                   Eigen::VectorXd& p_end,
                   const Eigen::VectorXd& scaled_stepsize,
                   const double H0,
                   std::size_t& n_leapfrog,
                   double& log_sum_weight,
                   double& sum_metro_prob) {
    if (depth == 0) {
      const bool valid = leapfrog_(z, scaled_stepsize);
      ++n_leapfrog;
      z_propose = z;

      double h = valid ? hamiltonian(z) :
        std::numeric_limits<double>::infinity();
      if (std::isnan(h)) {
        h = std::numeric_limits<double>::infinity();
      }
      if (!valid || h - H0 > max_delta_H_) {
        divergent_ = true;
      }

      double delta_H = H0 - h;
      if (std::isnan(delta_H)) {
        delta_H = -std::numeric_limits<double>::infinity();
      }
      log_sum_weight = log_sum_exp(log_sum_weight, delta_H);
      if (delta_H > 0.0) {
        sum_metro_prob += 1.0;
      } else if (std::isfinite(delta_H)) {
        sum_metro_prob += std::exp(delta_H);
      }

      p_sharp_beg = z.momentum;
      p_sharp_end = z.momentum;
      rho += z.momentum;
      p_beg = z.momentum;
      p_end = z.momentum;
      return !divergent_;
    }

    double log_sum_weight_init = -std::numeric_limits<double>::infinity();
    Eigen::VectorXd p_init_end(z.momentum.size());
    Eigen::VectorXd p_sharp_init_end(z.momentum.size());
    Eigen::VectorXd rho_init = Eigen::VectorXd::Zero(rho.size());

    const bool valid_init = build_tree_(
      depth - 1, z, z_propose, p_sharp_beg, p_sharp_init_end,
      rho_init, p_beg, p_init_end, scaled_stepsize, H0, n_leapfrog,
      log_sum_weight_init, sum_metro_prob);
    if (!valid_init) {
      return false;
    }

    PhasePoint z_propose_final = z;
    double log_sum_weight_final = -std::numeric_limits<double>::infinity();
    Eigen::VectorXd p_final_beg(z.momentum.size());
    Eigen::VectorXd p_sharp_final_beg(z.momentum.size());
    Eigen::VectorXd rho_final = Eigen::VectorXd::Zero(rho.size());

    const bool valid_final = build_tree_(
      depth - 1, z, z_propose_final, p_sharp_final_beg, p_sharp_end,
      rho_final, p_final_beg, p_end, scaled_stepsize, H0, n_leapfrog,
      log_sum_weight_final, sum_metro_prob);
    if (!valid_final) {
      return false;
    }

    const double log_sum_weight_subtree =
      log_sum_exp(log_sum_weight_init, log_sum_weight_final);
    log_sum_weight = log_sum_exp(log_sum_weight, log_sum_weight_subtree);

    if (log_sum_weight_final > log_sum_weight_subtree) {
      z_propose = std::move(z_propose_final);
    } else {
      const double probability =
        std::exp(log_sum_weight_final - log_sum_weight_subtree);
      if (uniform_() < probability) {
        z_propose = std::move(z_propose_final);
      }
    }

    Eigen::VectorXd rho_subtree = rho_init + rho_final;
    rho += rho_subtree;

    bool persist_criterion =
      compute_criterion_(p_sharp_beg, p_sharp_end, rho_subtree);
    rho_subtree = rho_init + p_final_beg;
    persist_criterion &=
      compute_criterion_(p_sharp_beg, p_sharp_final_beg, rho_subtree);
    rho_subtree = rho_final + p_init_end;
    persist_criterion &=
      compute_criterion_(p_sharp_init_end, p_sharp_end, rho_subtree);
    return persist_criterion;
  }
};

template <typename Leapfrog, typename Uniform>
NutsResult nuts_transition(PhasePoint& z,
                           const Eigen::VectorXd& scaled_stepsize,
                           const std::size_t max_tree_depth,
                           const double max_delta_H,
                           Leapfrog&& leapfrog, Uniform&& uniform) {
  NutsTransition<std::remove_reference_t<Leapfrog>,
                 std::remove_reference_t<Uniform>>
    transition(leapfrog, uniform, max_tree_depth, max_delta_H);
  return transition(z, scaled_stepsize);
}

} // namespace detail
} // namespace orbit
