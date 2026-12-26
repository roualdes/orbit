#include "apogee.hpp"
#include "summary.hpp"

#include <CLI/CLI.hpp>
#include <Eigen/Dense>

#include <cstddef>
#include <cstdint>
#include <format>
#include <iostream>
#include <string>

int main(int argc, char** argv) {

  std::uint64_t seed = 0;
  std::size_t num_warmup = 1'000;
  std::size_t num_iterations = 2'000;
  std::size_t segments = 0;
  std::size_t max_length = 2'048;
  double target_accept = 0.8;
  double shift_min = 0.25;
  std::string anchor = "radial";
  std::string move = "shift";
  std::string warmup_anchor = "tracking";
  std::size_t warmup_max_length = 256;
  std::size_t nuts_switch_length = 128;
  double nuts_switch_fraction = 0.5;
  std::string model_name = "normal";

  {
    CLI::App app{"Run orbit-window HMC with apogee segment boundaries."};

    app.add_option("--seed", seed, "Random seed (default 0 => random)")
      ->default_val(0)
      ->check(CLI::NonNegativeNumber);
    app.add_option("--warmup", num_warmup, "Number of warmup iterations")
      ->default_val(num_warmup)
      ->check(CLI::NonNegativeNumber);
    app.add_option("--iterations", num_iterations,
                   "Number of total iterations (warmup included)")
      ->default_val(num_iterations)
      ->check(CLI::NonNegativeNumber);
    app.add_option("--segments", segments,
                   "Segments in the window besides the current one")
      ->default_val(segments)
      ->check(CLI::NonNegativeNumber);
    app.add_option("--anchor", anchor,
                   "radial: apogees of |q - mu|^2 (mu the warmup mean); "
                   "potential: apogees of U (AAPS)")
      ->default_val(anchor)
      ->check(CLI::IsMember({"radial", "potential"}));
    app.add_option("--warmup-anchor", warmup_anchor,
                   "Radial anchor during warmup: tracking (mean of the "
                   "current warmup window, reset at each boundary) or "
                   "metric_mean (the latest metric window's mean)")
      ->default_val(warmup_anchor)
      ->check(CLI::IsMember({"tracking", "metric_mean"}));
    app.add_option("--warmup-max-length", warmup_max_length,
                   "Window cap in the metric windows of warmup "
                   "(0: --max-length)")
      ->default_val(warmup_max_length);
    app.add_option("--nuts-switch-length", nuts_switch_length,
                   "Warmup runs Stan's NUTS until a metric window closes with "
                   "a fraction of its trees longer than this (0: no NUTS)")
      ->default_val(nuts_switch_length);
    app.add_option("--nuts-switch-fraction", nuts_switch_fraction,
                   "Fraction of a metric window's trees that must be long")
      ->default_val(nuts_switch_fraction)
      ->check(CLI::Range(0.0, 1.0));
    app.add_option("--move", move, "Move within the window")
      ->default_val(move)
      ->check(CLI::IsMember({"multinomial", "antithetic", "shift"}));
    app.add_option("--shift-min", shift_min,
                   "shift: c ~ U(shift_min, 1 - shift_min)")
      ->default_val(shift_min);
    app.add_option("--max-length", max_length,
                   "Cap on the number of states in a window")
      ->default_val(max_length)
      ->check(CLI::PositiveNumber);
    app.add_option("--target-accept", target_accept,
                   "Step-size adaptation target")
      ->default_val(target_accept);
    app.add_option("--model", model_name, "Stan model name in ./stan");

    CLI11_PARSE(app, argc, argv);
  }

  const std::string model = std::format("./stan/{}_model.so", model_name);
  const std::string data = std::format("./stan/{}.json", model_name);
  const orbit::ApogeeOptions options{
    .seed = seed,
    .warmup = num_warmup,
    .target_accept = target_accept,
    .segments = segments,
    .anchor = anchor == "potential" ? orbit::ApogeeAnchor::potential
                                    : orbit::ApogeeAnchor::radial,
    .warmup_anchor = warmup_anchor == "metric_mean"
                       ? orbit::WarmupAnchor::metric_mean
                       : orbit::WarmupAnchor::tracking,
    .move = move == "multinomial" ? orbit::WindowMove::multinomial
          : move == "shift"       ? orbit::WindowMove::shift
                                  : orbit::WindowMove::antithetic,
    .shift_min = shift_min,
    .max_length = max_length,
    .warmup_max_length = warmup_max_length,
    .nuts_switch_length = nuts_switch_length,
    .nuts_switch_fraction = nuts_switch_fraction,
  };

  orbit::ApogeeWindow sampler(model, data, options);

  const std::size_t num_draws =
    num_iterations > num_warmup ? num_iterations - num_warmup : 0;
  Eigen::MatrixXd draws;
  std::size_t nfev_warmup = 0;
  std::size_t moved = 0;
  std::size_t too_long = 0;
  std::size_t divergent = 0;
  double sum_window = 0.0;
  double sum_leapfrog = 0.0;

  for (std::size_t n = 0; n < num_iterations; ++n) {
    Eigen::VectorXd draw = sampler.draw();
    if (n + 1 == num_warmup) {
      nfev_warmup = sampler.nfev_;
    }
    if (n >= num_warmup) {
      if (draws.size() == 0) {
        draws.resize(static_cast<Eigen::Index>(num_draws), draw.size());
      }
      draws.row(static_cast<Eigen::Index>(n - num_warmup)) = draw;
      moved += sampler.accepted();
      too_long += sampler.too_long();
      divergent += sampler.divergent();
      sum_window += static_cast<double>(sampler.trajectory_length());
      sum_leapfrog += static_cast<double>(sampler.n_leapfrog());
    }
  }

  std::cout << "Seed: " << sampler.seed() << '\n';
  std::cout << std::format("Anchor: {} (warmup: {}), move: {}, segments: {}, cap: {}\n",
                           anchor, warmup_anchor, move, segments, max_length);
  std::cout << "Stepsize: " << sampler.stepsize() << '\n';
  std::cout << std::format("NUTS warmup: switch length {}, fraction {}; "
                           "switched to apogee after draw {}\n",
                           nuts_switch_length, nuts_switch_fraction,
                           sampler.switched_after());
  const Eigen::Index head = std::min<Eigen::Index>(5, sampler.dim());
  std::cout << "Diagonal variance (first 5): "
            << sampler.variance().head(head).transpose() << '\n';
  std::cout << "Anchor mean (first 5): "
            << sampler.anchor_mean().head(head).transpose() << '\n';
  std::cout << "Gradient evals: warmup " << nfev_warmup << ", sampling "
            << sampler.nfev_ - nfev_warmup << '\n';
  if (num_draws > 0) {
    const double nd = static_cast<double>(num_draws);
    std::cout << std::format(
      "Mean window states: {:.2f}, mean leapfrog steps: {:.2f}, moved: {:.3f}, "
      "too long: {}, divergent: {}\n\n",
      sum_window / nd, sum_leapfrog / nd, moved / nd, too_long, divergent);

    const auto s = orbit::examples::summarize(draws);
    orbit::examples::print_summary(s);
    const double grads = static_cast<double>(sampler.nfev_ - nfev_warmup);
    std::cout << std::format("min ess per 1000 grads: mean {:.3f}, sd {:.3f}\n",
                             1e3 * s.ess_x.minCoeff() / grads,
                             1e3 * s.ess_x2.minCoeff() / grads);
  }

  return 0;
}
