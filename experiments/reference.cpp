// Reference moments from long runs of Stan's NUTS, for models whose
// posterior moments are not known exactly.
//
// BridgeStan models built with STAN_THREADS=false share one autodiff tape
// per process, so chains run as separate processes:
//
//   orbit-reference chain --model M --chain k --dir D ...   (one per chain)
//   orbit-reference combine --model M --dir D
//   orbit-reference run --config F --index i ...   (both, for one model)
//
// `chain` writes D/chain<k>.bin, the constrained draws as float64 in row
// order (draws x parameters), keeping every --thin'th of draws x thin
// iterations, and D/chain<k>.json with its settings and costs. `combine`
// pools every chain in D and writes reference/<M>.json: per parameter the
// mean, sd and sd_sq (the sd of (x - mean)^2) that include/reference.hpp
// reads, with each one's ESS and the rank-normalized R-hat, so the
// reference's own Monte Carlo error is on record.
//
// `run` does one entry of a config written by
// experiments/make_config_posteriordb.py references (the TIDE job
// orbit-reference-tide.yaml): it starts the entry's chains as child
// processes of this program, combines them, and, with --s3-bucket, uploads
// the reference to s3://<bucket>/<prefix>/<model>.json and the chains'
// settings and logs to <prefix>/logs/<model>/. Draws are not uploaded.
#include "diagnostics.hpp"
#include "stan.hpp"

#ifdef ORBIT_S3
#include "s3.hpp"
#endif

#include <CLI/CLI.hpp>
#include <Eigen/Dense>
#include <bridgestan.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <fcntl.h>
#include <spawn.h>
#include <unistd.h>
#include <sys/wait.h>

extern char** environ;

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

std::vector<std::string> split_names(const std::string& names) {
  std::vector<std::string> out;
  std::stringstream ss(names);
  std::string name;
  while (std::getline(ss, name, ',')) {
    out.push_back(name);
  }
  return out;
}

constexpr std::uint64_t mix_seed(std::uint64_t value) noexcept {
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

int run_chain(const std::string& model_name, std::size_t chain,
              std::uint64_t seed, std::size_t warmup, std::size_t draws,
              std::size_t thin, double target_accept,
              std::size_t max_tree_depth, const fs::path& dir) {
  thin = std::max<std::size_t>(1, thin);
  const std::string model = std::format("./stan/{}_model.so", model_name);
  const std::string data = std::format("./stan/{}.json", model_name);
  const std::uint64_t chain_seed =
    std::max<std::uint64_t>(1, mix_seed(seed ^ mix_seed(chain)));

  const mcmcpp::bsmodel names_model(model, data);
  const std::vector<std::string> names = split_names(names_model.param_names());

  orbit::Stan stan(model, data,
                  orbit::StanOptions{.seed = chain_seed,
                                    .warmup = warmup,
                                    .target_accept = target_accept,
                                    .max_tree_depth = max_tree_depth});

  const auto start = std::chrono::steady_clock::now();
  for (std::size_t i = 0; i < warmup; ++i) {
    stan.draw();
  }
  const std::size_t warmup_grads = stan.nfev_;
  const auto warmup_end = std::chrono::steady_clock::now();

  fs::create_directories(dir);
  std::ofstream bin(dir / std::format("chain{}.bin", chain), std::ios::binary);
  std::size_t divergences = 0;
  std::size_t max_depth_hits = 0;
  double accept_sum = 0.0;
  Eigen::VectorXd x;
  for (std::size_t i = 0; i < draws * thin; ++i) {
    x = stan.draw();
    if (static_cast<std::size_t>(x.size()) != names.size()) {
      std::cerr << "draw size " << x.size() << " differs from "
                << names.size() << " parameter names\n";
      return 1;
    }
    if ((i + 1) % thin == 0) {
      bin.write(reinterpret_cast<const char*>(x.data()),
                static_cast<std::streamsize>(x.size() * sizeof(double)));
    }
    divergences += stan.divergent_ ? 1 : 0;
    max_depth_hits += stan.tree_depth_ >= max_tree_depth ? 1 : 0;
    accept_sum += stan.accept_stat_;
  }
  bin.close();
  const auto end = std::chrono::steady_clock::now();

  const json meta = {
    {"model", model_name},
    {"chain", chain},
    {"seed", chain_seed},
    {"warmup", warmup},
    {"draws", draws},
    {"thin", thin},
    {"parameters", names.size()},
    {"names", names},
    {"target_accept", target_accept},
    {"max_tree_depth", max_tree_depth},
    {"stepsize", stan.stepsize()},
    {"warmup_grads", warmup_grads},
    {"sampling_grads", stan.nfev_ - warmup_grads},
    {"warmup_seconds", std::chrono::duration<double>(warmup_end - start).count()},
    {"sampling_seconds", std::chrono::duration<double>(end - warmup_end).count()},
    {"divergences", divergences},
    {"max_depth_hits", max_depth_hits},
    {"mean_accept_stat", accept_sum / static_cast<double>(draws * thin)},
  };
  std::ofstream(dir / std::format("chain{}.json", chain)) << meta.dump(1) << "\n";
  return 0;
}

int combine(const std::string& model_name, const fs::path& dir,
            const fs::path& out) {
  std::vector<json> metas;
  std::vector<Eigen::MatrixXd> chains;  // each parameters x draws
  for (std::size_t c = 0;; ++c) {
    const fs::path meta_path = dir / std::format("chain{}.json", c);
    if (!fs::exists(meta_path)) {
      break;
    }
    json meta = json::parse(std::ifstream(meta_path));
    const auto P = meta.at("parameters").get<Eigen::Index>();
    const auto N = meta.at("draws").get<Eigen::Index>();
    Eigen::MatrixXd x(P, N);
    std::ifstream bin(dir / std::format("chain{}.bin", c), std::ios::binary);
    bin.read(reinterpret_cast<char*>(x.data()),
             static_cast<std::streamsize>(x.size() * sizeof(double)));
    if (!bin) {
      std::cerr << "chain " << c << ": binary file is short\n";
      return 1;
    }
    metas.push_back(std::move(meta));
    chains.push_back(std::move(x));
  }
  if (chains.size() < 2) {
    std::cerr << "need at least two chains in " << dir << "\n";
    return 1;
  }
  const Eigen::Index P = chains.front().rows();
  Eigen::Index N = chains.front().cols();
  for (const auto& x : chains) {
    if (x.rows() != P) {
      std::cerr << "chains differ in parameters\n";
      return 1;
    }
    N = std::min(N, x.cols());
  }
  const auto C = static_cast<Eigen::Index>(chains.size());

  std::vector<double> mean(P), sd(P), sd_sq(P), ess_mean(P), ess_sq(P),
    ess_bulk(P), ess_tail(P), rhat(P);
  Eigen::MatrixXd m(C, N);
  for (Eigen::Index p = 0; p < P; ++p) {
    for (Eigen::Index c = 0; c < C; ++c) {
      m.row(c) = chains[static_cast<std::size_t>(c)].row(p).head(N);
    }
    const double mu = m.mean();
    const Eigen::MatrixXd sq = (m.array() - mu).square().matrix();
    const double var = sq.mean();
    const double var_sq = (sq.array() - var).square().mean();
    mean[p] = mu;
    sd[p] = std::sqrt(var);
    sd_sq[p] = std::sqrt(var_sq);
    ess_mean[p] = orbit::diagnostics::ess_mean(m);
    ess_sq[p] = orbit::diagnostics::ess_mean(sq);
    ess_bulk[p] = orbit::diagnostics::ess_bulk(m);
    ess_tail[p] = orbit::diagnostics::ess_tail(m);
    rhat[p] = orbit::diagnostics::rhat(m);
  }

  std::size_t divergences = 0, max_depth_hits = 0, grads = 0;
  double seconds = 0.0;
  for (const auto& meta : metas) {
    divergences += meta.at("divergences").get<std::size_t>();
    max_depth_hits += meta.at("max_depth_hits").get<std::size_t>();
    grads += meta.at("warmup_grads").get<std::size_t>() +
             meta.at("sampling_grads").get<std::size_t>();
    seconds += meta.at("warmup_seconds").get<double>() +
               meta.at("sampling_seconds").get<double>();
  }
  auto min_of = [](const std::vector<double>& v) {
    return *std::min_element(v.begin(), v.end());
  };
  auto max_of = [](const std::vector<double>& v) {
    return *std::max_element(v.begin(), v.end());
  };
  const auto& first = metas.front();
  const json ref = {
    {"model", model_name},
    {"source", std::format("Stan NUTS (orbit::Stan), {} chains x {} draws "
                           "(thin {}), warmup {}, target_accept {}",
                           C, N, first.value("thin", std::size_t{1}),
                           first.at("warmup").get<std::size_t>(),
                           first.at("target_accept").get<double>())},
    {"names", first.at("names")},
    {"mean", mean},
    {"sd", sd},
    {"sd_sq", sd_sq},
    {"ess_mean", ess_mean},
    {"ess_sq", ess_sq},
    {"ess_bulk", ess_bulk},
    {"ess_tail", ess_tail},
    {"rhat", rhat},
    {"chains", C},
    {"draws_per_chain", N},
    {"thin", first.value("thin", std::size_t{1})},
    {"divergences", divergences},
    {"max_depth_hits", max_depth_hits},
    {"total_grads", grads},
    {"total_seconds", seconds},
  };
  fs::create_directories(out.parent_path());
  std::ofstream(out) << ref.dump(1) << "\n";
  std::cout << std::format(
    "{}: {} chains x {} draws, min ess mean {:.0f} sq {:.0f} bulk {:.0f} tail "
    "{:.0f}, max rhat {:.4f}, divergences {}, max depth hits {}, {:.0f} s\n",
    model_name, C, N, min_of(ess_mean), min_of(ess_sq), min_of(ess_bulk),
    min_of(ess_tail), max_of(rhat), divergences, max_depth_hits, seconds);
  return 0;
}

// Starts `program chain ...` for each chain with its output in
// dir/chain<k>.log, and waits for all of them. Returns how many failed.
std::size_t spawn_chains(const std::string& program, const json& job,
                         const fs::path& dir) {
  const auto model = job.at("model_name").get<std::string>();
  const auto chains = job.at("chains").get<std::size_t>();
  std::vector<pid_t> pids;
  for (std::size_t c = 0; c < chains; ++c) {
    std::vector<std::string> args = {
      program, "chain",
      "--model", model,
      "--chain", std::to_string(c),
      "--dir", dir.string(),
      "--seed", std::to_string(job.at("seed").get<std::uint64_t>()),
      "--warmup", std::to_string(job.at("warmup").get<std::size_t>()),
      "--draws", std::to_string(job.at("draws").get<std::size_t>()),
      "--thin", std::to_string(job.value("thin", std::size_t{1})),
      "--target-accept", std::format("{}", job.at("target_accept").get<double>()),
      "--max-tree-depth", std::to_string(job.value("max_tree_depth", std::size_t{10})),
    };
    std::vector<char*> argv;
    for (auto& a : args) {
      argv.push_back(a.data());
    }
    argv.push_back(nullptr);

    const std::string log = (dir / std::format("chain{}.log", c)).string();
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, log.c_str(),
                                     O_WRONLY | O_CREAT | O_TRUNC, 0644);
    posix_spawn_file_actions_adddup2(&actions, STDOUT_FILENO, STDERR_FILENO);
    pid_t pid = 0;
    const int err = posix_spawnp(&pid, program.c_str(), &actions, nullptr,
                                 argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    if (err != 0) {
      throw std::runtime_error(std::format("could not start chain {}: {}", c,
                                           std::strerror(err)));
    }
    pids.push_back(pid);
  }
  std::size_t failed = 0;
  for (std::size_t c = 0; c < pids.size(); ++c) {
    int status = 0;
    waitpid(pids[c], &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
      std::cerr << "chain " << c << " of " << model << " failed; see "
                << (dir / std::format("chain{}.log", c)).string() << "\n";
      ++failed;
    }
  }
  return failed;
}

} // namespace

int main(int argc, char** argv) {
  CLI::App app{"Reference moments from long Stan runs"};
  app.require_subcommand(1);

  std::string model_name;
  fs::path dir;

  auto* chain_cmd = app.add_subcommand("chain", "Run one chain");
  std::size_t chain = 0, warmup = 2'000, draws = 50'000, thin = 1,
              max_tree_depth = 10;
  std::uint64_t seed = 1;
  double target_accept = 0.9;
  chain_cmd->add_option("--model", model_name, "Stan model name in ./stan")
    ->required();
  chain_cmd->add_option("--dir", dir, "Directory for chain files")->required();
  chain_cmd->add_option("--chain", chain, "Chain index");
  chain_cmd->add_option("--seed", seed, "Base seed");
  chain_cmd->add_option("--warmup", warmup, "Warmup iterations");
  chain_cmd->add_option("--draws", draws, "Draws kept after warmup");
  chain_cmd->add_option("--thin", thin,
                        "Keep every thin'th draw (draws x thin iterations)");
  chain_cmd->add_option("--target-accept", target_accept,
                        "Step size adaptation target");
  chain_cmd->add_option("--max-tree-depth", max_tree_depth, "NUTS tree depth cap");

  auto* combine_cmd = app.add_subcommand("combine", "Pool chains into a reference");
  fs::path out;
  combine_cmd->add_option("--model", model_name, "Stan model name in ./stan")
    ->required();
  combine_cmd->add_option("--dir", dir, "Directory of chain files")->required();
  combine_cmd->add_option("--out", out,
                          "Output file (default reference/<model>.json)");

  auto* run_cmd = app.add_subcommand(
    "run", "Run and combine the chains of one config entry");
  fs::path config, work_dir = "output/reference", out_dir = "reference";
  std::size_t index = 0;
  std::string s3_bucket, s3_endpoint = "rook-ceph-rgw-tide.rook-tide",
                         s3_prefix = "orbit/references";
  bool s3_https = false;
  run_cmd->add_option("--config", config, "Config file (a JSON list)")->required();
  run_cmd->add_option("--index", index, "Entry of the config to run")->required();
  run_cmd->add_option("--work-dir", work_dir,
                      "Chain files go to <work-dir>/<model>/")
    ->default_val(work_dir);
  run_cmd->add_option("--out-dir", out_dir,
                      "Reference goes to <out-dir>/<model>.json (without S3)")
    ->default_val(out_dir);
  run_cmd->add_option("--s3-bucket", s3_bucket,
                      "Upload the reference to this S3 bucket (needs -DORBIT_S3=ON)");
  run_cmd->add_option("--s3-endpoint", s3_endpoint,
                      "S3 endpoint host[:port]; TIDE's in-cluster gateway by default")
    ->default_val(s3_endpoint);
  run_cmd->add_option("--s3-prefix", s3_prefix, "Object key prefix")
    ->default_val(s3_prefix);
  run_cmd->add_flag("--s3-https", s3_https, "Use HTTPS for the S3 endpoint");

  CLI11_PARSE(app, argc, argv);

  try {
    if (chain_cmd->parsed()) {
      return run_chain(model_name, chain, seed, warmup, draws, thin,
                       target_accept, max_tree_depth, dir);
    }
    if (run_cmd->parsed()) {
#ifdef ORBIT_S3
      std::optional<orbit::S3Store> s3;
      if (!s3_bucket.empty()) {
        s3.emplace(orbit::S3Options{
          .endpoint = s3_endpoint,
          .https = s3_https,
          .bucket = s3_bucket,
          .access_key = orbit::require_env("TIDE_ACCESS_KEY"),
          .secret_key = orbit::require_env("TIDE_SECRET_KEY")});
        s3->check_bucket();  // before hours of sampling
      }
#else
      if (!s3_bucket.empty()) {
        throw std::runtime_error(
          "--s3-bucket needs orbit-reference built with -DORBIT_S3=ON");
      }
#endif
      const json jobs = json::parse(std::ifstream(config));
      if (!jobs.is_array() || index >= jobs.size()) {
        throw std::runtime_error(std::format(
          "{} has no entry {}", config.string(), index));
      }
      const json& job = jobs.at(index);
      const auto model = job.at("model_name").get<std::string>();
      const fs::path model_dir = work_dir / model;
      fs::remove_all(model_dir);  // a restarted pod starts over
      fs::create_directories(model_dir);
      std::cout << "running " << job.at("chains").get<std::size_t>()
                << " chains of " << model << "\n" << std::flush;

      const std::size_t failed = spawn_chains(argv[0], job, model_dir);
      fs::path ref_path = out_dir / (model + ".json");
#ifdef ORBIT_S3
      if (s3) {
        ref_path = model_dir / (model + ".json");
      }
#endif
      const int status = failed > 0 ? 1 : combine(model, model_dir, ref_path);
      for (const auto& entry : fs::directory_iterator(model_dir)) {
        if (entry.path().extension() == ".bin") {
          fs::remove(entry.path());
        }
      }
#ifdef ORBIT_S3
      if (s3) {
        // Logs and chain settings first, so a failed model leaves them too.
        for (const auto& entry : fs::directory_iterator(model_dir)) {
          const auto name = entry.path().filename().string();
          if (name.starts_with("chain")) {
            s3->publish(entry.path(),
                        std::format("{}/logs/{}/{}", s3_prefix, model, name),
                        name.ends_with(".json") ? "application/json" : "text/plain");
          }
        }
        if (status == 0) {
          s3->publish(ref_path, std::format("{}/{}.json", s3_prefix, model),
                      "application/json");
        }
      }
#endif
      return status;
    }
    if (out.empty()) {
      out = fs::path("reference") / (model_name + ".json");
    }
    return combine(model_name, dir, out);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
