#pragma once

#include "diagnostics.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

// Quick single-chain summaries for local development, with the
// diagnostics of include/diagnostics.hpp (ESS for the mean and for the sd).
// Single-chain ESS values are rough; experiments estimate error across
// replications.
namespace orbit::examples {

struct Summary {
  Eigen::VectorXd mean;
  Eigen::VectorXd sd;
  Eigen::VectorXd ess_x;
  Eigen::VectorXd ess_x2;
};

inline Summary summarize(const Eigen::MatrixXd& draws) {
  const Eigen::Index D = draws.cols();
  Summary s{Eigen::VectorXd(D), Eigen::VectorXd(D), Eigen::VectorXd(D),
            Eigen::VectorXd(D)};
  for (Eigen::Index d = 0; d < D; ++d) {
    const Eigen::VectorXd x = draws.col(d);
    s.mean(d) = x.mean();
    s.sd(d) = std::sqrt((x.array() - s.mean(d)).square().sum() /
                        static_cast<double>(x.size() - 1));
    const Eigen::MatrixXd chain = x.transpose();
    s.ess_x(d) = diagnostics::ess_mean(chain);
    s.ess_x2(d) = diagnostics::ess_sd(chain);
  }
  return s;
}

inline void print_summary(const Summary& s, const std::size_t max_rows = 10) {
  const Eigen::Index D = s.mean.size();
  std::cout << std::format("{:>6} {:>12} {:>12} {:>10} {:>10}\n", "param",
                           "mean", "sd", "ess_mean", "ess_sd");
  for (Eigen::Index d = 0; d < std::min<Eigen::Index>(D, max_rows); ++d) {
    std::cout << std::format("{:>6} {:>12.4f} {:>12.4f} {:>10.1f} {:>10.1f}\n",
                             d, s.mean(d), s.sd(d), s.ess_x(d), s.ess_x2(d));
  }
  if (D > static_cast<Eigen::Index>(max_rows)) {
    std::cout << std::format("   ... {} more\n", D - static_cast<Eigen::Index>(max_rows));
  }
  std::cout << std::format("min ess_mean {:.1f}, min ess_sd {:.1f}\n",
                           s.ess_x.minCoeff(), s.ess_x2.minCoeff());
}

} // namespace orbit::examples
