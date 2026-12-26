#include "stan.hpp"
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
  double target_accept = 0.8;
  std::string model_name = "normal";

  {
    CLI::App app{"Run the standalone Stan-style NUTS sampler."};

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
    app.add_option("--target-accept", target_accept,
                   "Step-size adaptation target")
      ->default_val(target_accept);
    app.add_option("--model", model_name, "Stan model name in ./stan");

    CLI11_PARSE(app, argc, argv);
  }

  const std::string model = std::format("./stan/{}_model.so", model_name);
  const std::string data = std::format("./stan/{}.json", model_name);
  const orbit::StanOptions options{
    .seed = seed,
    .warmup = num_warmup,
    .target_accept = target_accept,
  };

  orbit::Stan sampler(model, data, options);

  const std::size_t num_draws =
    num_iterations > num_warmup ? num_iterations - num_warmup : 0;
  Eigen::MatrixXd draws;
  std::size_t nfev_warmup = 0;
  std::size_t divergent = 0;
  double tree_depth = 0.0;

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
      divergent += sampler.divergent();
      tree_depth += static_cast<double>(sampler.tree_depth());
    }
  }

  std::cout << "Seed: " << sampler.seed() << '\n';
  std::cout << "Stepsize: " << sampler.stepsize() << '\n';
  std::cout << "Diagonal variance (first 5): "
            << sampler.variance().head(std::min<Eigen::Index>(5, sampler.dim())).transpose()
            << '\n';
  std::cout << "Gradient evals: warmup " << nfev_warmup << ", sampling "
            << sampler.nfev_ - nfev_warmup << '\n';
  std::cout << "Mean acceptance statistic: " << sampler.acceptance_rate_ << '\n';
  if (num_draws > 0) {
    std::cout << "Divergent (sampling): " << divergent << '\n';
    std::cout << std::format("Mean tree depth (sampling): {:.2f}\n\n",
                             tree_depth / num_draws);

    const auto s = orbit::examples::summarize(draws);
    orbit::examples::print_summary(s);
    const double grads = static_cast<double>(sampler.nfev_ - nfev_warmup);
    std::cout << std::format("min ess per 1000 grads: mean {:.3f}, sd {:.3f}\n",
                             1e3 * s.ess_x.minCoeff() / grads,
                             1e3 * s.ess_x2.minCoeff() / grads);
  }

  return 0;
}
