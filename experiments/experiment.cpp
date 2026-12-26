#include "chain.hpp"
#include "metrics.hpp"
#include "reference.hpp"
#include "apogee.hpp"
#include "stan.hpp"

#ifdef ORBIT_S3
#include "s3.hpp"
#endif

#include <CLI/CLI.hpp>
#include <Eigen/Dense>
#include <highfive/highfive.hpp>
#include <highfive/eigen.hpp>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

using json = nlohmann::json;

json parse_json(const std::filesystem::path& config_path, std::size_t index) {
  std::ifstream input(config_path);
  if (!input.is_open()) {
    throw std::runtime_error("Could not open JSON configuration file: " +
                             config_path.string());
  }

  json document;
  try {
    input >> document;
  } catch (const json::parse_error& error) {
    throw std::runtime_error("Could not parse JSON configuration file '" +
                             config_path.string() + "': " + error.what());
  }

  if (!document.is_array()) {
    throw std::runtime_error("Expected the top-level JSON value in '" +
                             config_path.string() + "' to be an array");
  }
  if (index >= document.size()) {
    throw std::out_of_range(
      "Configuration index " + std::to_string(index) +
      " is outside the valid range 0.." +
      (document.empty() ? std::string{"0 (configuration array is empty)"}
                        : std::to_string(document.size() - 1)));
  }
  return document.at(index);
}

constexpr std::uint64_t mix_seed(std::uint64_t value) noexcept {
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

std::uint64_t make_chain_seed(std::uint64_t base_seed, std::size_t job_index,
                              std::size_t replication, std::size_t chain) {
  const std::uint64_t stream =
    mix_seed(static_cast<std::uint64_t>(job_index)) ^
    mix_seed((static_cast<std::uint64_t>(replication) << 32) |
             static_cast<std::uint64_t>(chain));
  const std::uint64_t seed = mix_seed(base_seed ^ stream);
  // Every sampler reserves zero to request a nondeterministic seed.
  return seed == 0 ? std::numeric_limits<std::uint64_t>::max() : seed;
}

std::filesystem::path make_output_dir(const std::filesystem::path& root,
                                      std::size_t index) {
  const std::filesystem::path dir = root / std::to_string(index);
  std::error_code error;
  std::filesystem::create_directories(dir, error);
  if (error) {
    throw std::runtime_error("Could not create output directory '" +
                             dir.string() + "': " + error.message());
  }
  return dir;
}

template <typename T>
T get_or(const json& cfg, const char* key, T fallback) {
  return cfg.contains(key) ? cfg.at(key).get<T>() : fallback;
}

void write_chain(HighFive::Group& group, const orbit::ChainRecord& r) {
  group.createDataSet("seed", std::to_string(r.seed));
  group.createDataSet("draws", r.draws);
  group.createDataSet("log_density", r.log_density);
  group.createDataSet("nfev", r.nfev);
  group.createDataSet("accept_stat", r.accept_stat);
  group.createDataSet("divergent", r.divergent);
  group.createDataSet("n_leapfrog", r.n_leapfrog);
  group.createDataSet("energy", r.energy);
  group.createDataSet("stepsize", r.stepsize);
  group.createDataSet("elapsed", r.elapsed);
  group.createDataSet("variance", r.variance);
  if (r.tree_depth.size() > 0) {
    group.createDataSet("tree_depth", r.tree_depth);
  }
  if (r.trajectory_length.size() > 0) {
    group.createDataSet("trajectory_length", r.trajectory_length);
    group.createDataSet("accepted", r.accepted);
  }
  group.createAttribute("warmup_grads", r.warmup_grads);
  group.createAttribute("sampling_grads", r.sampling_grads);
  group.createAttribute("warmup_seconds", r.warmup_seconds);
  group.createAttribute("sampling_seconds", r.sampling_seconds);
}

int main(int argc, char** argv) {

  std::string config = "experiments/config-apogee-hybrid.json";
  std::string output_dir = "output";
  std::size_t index = 0;
  // S3 upload (TIDE): with --s3-bucket the job's files are uploaded to
  // s3://<bucket>/<prefix>/<index>/ and removed locally once verified.
  // Credentials come from TIDE_ACCESS_KEY and TIDE_SECRET_KEY.
  std::string s3_bucket;
  std::string s3_endpoint = "rook-ceph-rgw-tide.rook-tide";
  std::string s3_prefix = "orbit";
  bool s3_https = false;

  {
    CLI::App app{"Run one experiment job: Stan or the apogee window sampler."};
    app.add_option("--config", config, "Path to a JSON array of jobs")
      ->default_val(config);
    app.add_option("--index", index, "Index of the job in the config array")
      ->default_val(0)
      ->check(CLI::NonNegativeNumber);
    app.add_option("--output-dir", output_dir,
                   "Root directory for experiment output")
      ->default_val(output_dir);
    app.add_option("--s3-bucket", s3_bucket,
                   "Upload output to this S3 bucket (needs -DORBIT_S3=ON)");
    app.add_option("--s3-endpoint", s3_endpoint,
                   "S3 endpoint host[:port]; TIDE's in-cluster gateway by "
                   "default")
      ->default_val(s3_endpoint);
    app.add_option("--s3-prefix", s3_prefix,
                   "Object key prefix; files go to <prefix>/<index>/")
      ->default_val(s3_prefix);
    app.add_flag("--s3-https", s3_https, "Use HTTPS for the S3 endpoint");
    CLI11_PARSE(app, argc, argv);
  }

#ifdef ORBIT_S3
  std::optional<orbit::S3Store> s3;
  if (!s3_bucket.empty()) {
    s3.emplace(orbit::S3Options{
      .endpoint = s3_endpoint,
      .https = s3_https,
      .bucket = s3_bucket,
      .access_key = orbit::require_env("TIDE_ACCESS_KEY"),
      .secret_key = orbit::require_env("TIDE_SECRET_KEY")});
    s3->check_bucket();
  }
#else
  if (!s3_bucket.empty()) {
    throw std::runtime_error(
      "--s3-bucket needs orbit-experiment built with -DORBIT_S3=ON");
  }
#endif

  const json cfg = parse_json(config, index);
  const std::string model_name = cfg.at("model_name").get<std::string>();
  const std::string sampler = cfg.at("sampler").get<std::string>();
  const std::uint64_t base_seed = cfg.at("seed").get<std::uint64_t>();
  // Either a fixed number of iterations per chain (warmup included), or a
  // total gradient budget per chain (constructor and warmup included), in
  // which case a replication's chains run their warmups and then take one
  // draw each per round until their gradients together reach
  // chains * total_grads (at least min_draws draws each).
  const std::size_t total_grads = get_or<std::size_t>(cfg, "total_grads", 0);
  const bool budget_mode = total_grads > 0;
  const std::size_t min_draws = get_or<std::size_t>(cfg, "min_draws", 100);
  const std::size_t iterations = budget_mode
    ? get_or<std::size_t>(cfg, "max_draws", 10'000'000)
    : cfg.at("iterations").get<std::size_t>();
  const std::size_t warmup = cfg.at("warmup").get<std::size_t>();
  const std::size_t chains = get_or<std::size_t>(cfg, "chains", 4);
  const std::size_t replications = get_or<std::size_t>(cfg, "replications", 1);
  const double target_accept = get_or(cfg, "target_accept", 0.8);
  if (sampler != "stan" && sampler != "apogee") {
    throw std::invalid_argument("sampler must be \"stan\" or \"apogee\"");
  }
  if (chains < 1 || replications < 1 || iterations <= warmup) {
    throw std::invalid_argument(
      "need chains >= 1, replications >= 1, and iterations > warmup");
  }

  // apogee only: segments besides the current one, the anchor of the
  // segment boundaries ("radial" or "potential"), the move within the
  // window ("multinomial", "antithetic" or "shift"), shift_min, and
  // max_length, the cap on the states in a window.
  const std::size_t max_length =
    get_or(cfg, "max_length", orbit::ApogeeOptions{}.max_length);
  const std::size_t segments =
    get_or(cfg, "segments", orbit::ApogeeOptions{}.segments);
  const std::string anchor_name = get_or(cfg, "anchor", std::string{"radial"});
  if (anchor_name != "radial" && anchor_name != "potential") {
    throw std::invalid_argument("anchor must be \"radial\" or \"potential\"");
  }
  // Radial anchor during warmup: "tracking" or "metric_mean".
  const std::string warmup_anchor_name =
    get_or(cfg, "warmup_anchor", std::string{"tracking"});
  if (warmup_anchor_name != "tracking" && warmup_anchor_name != "metric_mean") {
    throw std::invalid_argument(
      "warmup_anchor must be \"tracking\" or \"metric_mean\"");
  }
  // Window cap in the metric windows of warmup (0: max_length).
  const std::size_t warmup_max_length = get_or<std::size_t>(
    cfg, "warmup_max_length", orbit::ApogeeOptions{}.warmup_max_length);
  // NUTS warmup phase: switch to apogee windows at the first metric-window
  // close with nuts_switch_fraction of its trees longer than
  // nuts_switch_length (0: no NUTS phase).
  const std::size_t nuts_switch_length = get_or<std::size_t>(
    cfg, "nuts_switch_length", orbit::ApogeeOptions{}.nuts_switch_length);
  const double nuts_switch_fraction = get_or(
    cfg, "nuts_switch_fraction", orbit::ApogeeOptions{}.nuts_switch_fraction);
  const std::string move_name = get_or(cfg, "move", std::string{"shift"});
  if (move_name != "multinomial" && move_name != "antithetic" &&
      move_name != "shift") {
    throw std::invalid_argument(
      "move must be \"multinomial\", \"antithetic\" or \"shift\"");
  }
  const double shift_min =
    get_or(cfg, "shift_min", orbit::ApogeeOptions{}.shift_min);
  // Write every chain's traces to HDF5 (large for big models); metrics and
  // the summary are always written.
  const bool save_chains = get_or(cfg, "save_chains", true);
  // Write each replication's per-parameter draw means and second central
  // moments to the metrics JSON, so error metrics can be computed later
  // against a reference made after the run.
  const bool save_moments = get_or(cfg, "save_moments", false);

  const std::string label = get_or(
    cfg, "label",
    sampler == "apogee"
      ? std::format("apogee-{}-{}-K{}", anchor_name, move_name, segments)
      : sampler);
  const std::string model = std::format("./stan/{}_model.so", model_name);
  const std::string data = std::format("./stan/{}.json", model_name);
  // Known moments for error metrics, from reference/<model>.json if present.
  const std::optional<orbit::Reference> reference =
    orbit::find_reference(model_name);

  auto make_stan = [&](std::size_t r, std::size_t c) {
    return std::make_unique<orbit::Stan>(
      model, data,
      orbit::StanOptions{.seed = make_chain_seed(base_seed, index, r, c),
                        .warmup = warmup,
                        .target_accept = target_accept});
  };
  auto make_apogee = [&](std::size_t r, std::size_t c) {
    return std::make_unique<orbit::ApogeeWindow>(
      model, data,
      orbit::ApogeeOptions{
        .seed = make_chain_seed(base_seed, index, r, c),
        .warmup = warmup,
        .target_accept = target_accept,
        .segments = segments,
        .anchor = anchor_name == "potential" ? orbit::ApogeeAnchor::potential
                                             : orbit::ApogeeAnchor::radial,
        .warmup_anchor = warmup_anchor_name == "metric_mean"
                           ? orbit::WarmupAnchor::metric_mean
                           : orbit::WarmupAnchor::tracking,
        .move = move_name == "multinomial" ? orbit::WindowMove::multinomial
              : move_name == "shift"       ? orbit::WindowMove::shift
                                           : orbit::WindowMove::antithetic,
        .shift_min = shift_min,
        .max_length = max_length,
        .warmup_max_length = warmup_max_length,
        .nuts_switch_length = nuts_switch_length,
        .nuts_switch_fraction = nuts_switch_fraction});
  };
  // One replication: a fixed number of iterations per chain, one chain at a
  // time, or a total gradient budget with the chains in lockstep.
  auto run_replication = [&](std::size_t r, auto make) {
    using Ptr = decltype(make(r, std::size_t{0}));
    std::vector<orbit::ChainRecord> records;
    if (budget_mode) {
      std::vector<Ptr> samplers;
      for (std::size_t c = 0; c < chains; ++c) {
        samplers.push_back(make(r, c));
      }
      return orbit::run_chains_budget(samplers, warmup, total_grads, min_draws,
                                     iterations);
    }
    for (std::size_t c = 0; c < chains; ++c) {
      auto s = make(r, c);
      records.push_back(orbit::run_chain(*s, warmup, iterations));
    }
    return records;
  };

  const auto dir = make_output_dir(output_dir, index);
  const auto h5_path = dir / (model_name + "_" + label + ".h5");
  const auto metrics_path = dir / (model_name + "_" + label + "_metrics.json");
  // The HDF5 file is closed at the end of this block, before any upload.
  {
  HighFive::File h5(h5_path.string(), HighFive::File::Truncate);
  auto top = h5.createGroup(model_name + "/" + label);
  top.createAttribute("config", cfg.dump());
  top.createAttribute("iterations", budget_mode ? std::size_t{0} : iterations);
  top.createAttribute("total_grads", total_grads);
  top.createAttribute("warmup", warmup);
  top.createAttribute("chains", chains);
  top.createAttribute("replications", replications);

  auto finite = [](double v) { return std::isfinite(v) ? json(v) : json(nullptr); };
  json summary = {{"config", cfg}, {"label", label},
                  {"reference", reference ? json(reference->source) : json(nullptr)},
                  {"replications", json::array()}};
  std::vector<orbit::Metrics> all_metrics;
  for (std::size_t r = 0; r < replications; ++r) {
    std::vector<orbit::ChainRecord> records = sampler == "stan"
      ? run_replication(r, make_stan)
      : run_replication(r, make_apogee);
    if (save_chains) {
      for (std::size_t c = 0; c < chains; ++c) {
        auto group = top.createGroup(std::format("rep{}/chain{}", r, c));
        write_chain(group, records[c]);
      }
    }
    const orbit::Metrics m =
      orbit::compute_metrics(records, reference ? &*reference : nullptr);
    all_metrics.push_back(m);
    auto mgroup = top.createGroup(std::format("rep{}/metrics", r));
    json row = json::object();
    for (const auto& [name, value] : m.table()) {
      mgroup.createAttribute(name, value);
      row[name] = finite(value);
    }
    if (save_moments) {
      row["draw_mean"] = std::vector<double>(m.draw_mean.begin(), m.draw_mean.end());
      row["draw_m2"] = std::vector<double>(m.draw_m2.begin(), m.draw_m2.end());
    }
    summary["replications"].push_back(row);
    std::cout << std::format(
      "{} {} rep {}: min ess bulk {:.0f} tail {:.0f} mean {:.0f} sd {:.0f}, "
      "max rhat {:.4f}, error ess mean {:.0f} sq {:.0f}, grads {:.0f} + {:.0f}, "
      "seconds {:.2f} + {:.2f}\n",
      model_name, label, r, m.min_ess_bulk, m.min_ess_tail, m.min_ess_mean,
      m.min_ess_sd, m.max_rhat, m.err_ess_mean, m.err_ess_sq, m.warmup_grads,
      m.sampling_grads, m.warmup_seconds, m.sampling_seconds);
  }

  // Across replications: median, min and max of every metric, plus
  // error-implied ESS pooled over replications.
  const orbit::ReplicationSummary rs = orbit::summarize_replications(all_metrics);
  auto sgroup = top.createGroup("summary");
  json across = {{"replications", rs.replications}, {"median", json::object()},
                 {"min", json::object()}, {"max", json::object()},
                 {"pooled", json::object()}};
  for (std::size_t i = 0; i < rs.names.size(); ++i) {
    across["median"][rs.names[i]] = finite(rs.median[i]);
    across["min"][rs.names[i]] = finite(rs.min[i]);
    across["max"][rs.names[i]] = finite(rs.max[i]);
    sgroup.createAttribute("median_" + rs.names[i], rs.median[i]);
    sgroup.createAttribute("min_" + rs.names[i], rs.min[i]);
    sgroup.createAttribute("max_" + rs.names[i], rs.max[i]);
  }
  for (const auto& [name, value] : rs.pooled) {
    across["pooled"][name] = finite(value);
    sgroup.createAttribute(name, value);
  }
  summary["summary"] = across;
  std::ofstream(metrics_path) << summary.dump(2) << '\n';
  }

#ifdef ORBIT_S3
  if (s3) {
    const std::string key = std::format("{}/{}/", s3_prefix, index);
    // HDF5 first: a metrics file in the bucket marks a finished job.
    s3->publish(h5_path, key + h5_path.filename().string(),
                "application/x-hdf5");
    s3->publish(metrics_path, key + metrics_path.filename().string(),
                "application/json");
  }
#endif
  return 0;
}
