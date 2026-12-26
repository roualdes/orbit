#pragma once

#include <Eigen/Dense>
#include <nlohmann/json.hpp>

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>

namespace orbit {

// Known posterior moments of each constrained parameter, for error metrics:
// the mean, the sd, and sd_sq, the sd of (x - mean)^2. Files are written by
// reference/make_reference.py.
struct Reference {
  std::string source;
  Eigen::VectorXd mean;
  Eigen::VectorXd sd;
  Eigen::VectorXd sd_sq;

  Eigen::Index size() const { return mean.size(); }
};

namespace detail {

inline Eigen::VectorXd json_vector(const nlohmann::json& j, const char* key) {
  const auto& a = j.at(key);
  Eigen::VectorXd v(static_cast<Eigen::Index>(a.size()));
  for (std::size_t i = 0; i < a.size(); ++i) {
    v(static_cast<Eigen::Index>(i)) = a[i].get<double>();
  }
  return v;
}

} // namespace detail

inline Reference load_reference(const std::filesystem::path& path) {
  std::ifstream in(path);
  if (!in.is_open()) {
    throw std::runtime_error("Could not open reference file: " +
                             path.string());
  }
  const nlohmann::json j = nlohmann::json::parse(in);
  Reference r{j.value("source", std::string{}), detail::json_vector(j, "mean"),
              detail::json_vector(j, "sd"), detail::json_vector(j, "sd_sq")};
  if (r.sd.size() != r.size() || r.sd_sq.size() != r.size()) {
    throw std::runtime_error("Reference file " + path.string() +
                             ": mean, sd and sd_sq differ in length");
  }
  if (!(r.sd.array() > 0.0).all() || !(r.sd_sq.array() > 0.0).all()) {
    throw std::runtime_error("Reference file " + path.string() +
                             ": sd and sd_sq must be positive");
  }
  return r;
}

// reference/<model>.json if it exists.
inline std::optional<Reference> find_reference(const std::string& model_name,
                                               const std::filesystem::path& dir =
                                                 "reference") {
  const auto path = dir / (model_name + ".json");
  if (!std::filesystem::exists(path)) {
    return std::nullopt;
  }
  return load_reference(path);
}

} // namespace orbit
