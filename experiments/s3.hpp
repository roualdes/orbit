#pragma once

// Upload of experiment output to S3 (TIDE's Ceph object store), adapted from
// klhr's experiments/minio.hpp. Built only with -DORBIT_S3=ON.

#include <miniocpp/client.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

namespace orbit {

inline std::string require_env(const char* name) {
  const char* value = std::getenv(name);
  if (!value || !*value) {
    throw std::runtime_error(std::string{"Missing environment variable: "} +
                             name);
  }
  return value;
}

struct S3Options {
  std::string endpoint;  // host[:port], no scheme
  bool https = false;
  std::string bucket;
  std::string access_key;
  std::string secret_key;
  std::size_t upload_attempts = 5;
};

class S3Store {
public:
  explicit S3Store(S3Options options) :
    provider_(options.access_key, options.secret_key),
    base_url_(options.endpoint, options.https),
    client_(base_url_, &provider_),
    bucket_(std::move(options.bucket)),
    upload_attempts_(std::max<std::size_t>(1, options.upload_attempts)) {
    if (!base_url_) {
      throw std::runtime_error("Invalid S3 endpoint '" + options.endpoint +
                               "': " + base_url_.Error().String());
    }
  }

  // Fails fast, before any sampling, on a bad endpoint, bad credentials or a
  // missing bucket.
  void check_bucket() {
    minio::s3::BucketExistsArgs args;
    args.bucket = bucket_;
    auto resp = client_.BucketExists(args);
    if (!resp) {
      throw std::runtime_error("S3 bucket check failed for '" + bucket_ +
                               "': " + resp.error().String());
    }
    if (!resp->exist) {
      throw std::runtime_error("S3 bucket '" + bucket_ + "' does not exist");
    }
  }

  // Uploads local_path to s3://bucket/object_key, checks the stored size,
  // retrying with exponential backoff, and then removes the local file.
  void publish(const std::filesystem::path& local_path,
               const std::string& object_key,
               const std::string& content_type) {
    const std::uintmax_t local_size = std::filesystem::file_size(local_path);
    std::string last_error;
    for (std::size_t attempt = 1; attempt <= upload_attempts_; ++attempt) {
      minio::s3::UploadObjectArgs upload_args;
      upload_args.bucket = bucket_;
      upload_args.object = object_key;
      upload_args.filename = local_path.string();
      upload_args.content_type = content_type;
      auto upload = client_.UploadObject(upload_args);

      if (upload) {
        minio::s3::StatObjectArgs stat_args;
        stat_args.bucket = bucket_;
        stat_args.object = object_key;
        auto stat = client_.StatObject(stat_args);
        if (stat && static_cast<std::uintmax_t>(stat->size) == local_size) {
          std::error_code error;
          std::filesystem::remove(local_path, error);
          if (error) {
            // The object is stored and verified, so this is only a warning.
            std::cerr << "Warning: could not remove local output '"
                      << local_path.string() << "': " << error.message()
                      << '\n';
          }
          std::cout << "uploaded s3://" << bucket_ << '/' << object_key
                    << " (" << local_size << " bytes)\n";
          return;
        }
        last_error = stat ? std::format("remote size {} does not match local "
                                        "size {}", stat->size, local_size)
                          : "StatObject failed: " + stat.error().String();
      } else {
        last_error = upload.error().String();
      }

      if (attempt < upload_attempts_) {
        const auto delay = std::chrono::seconds(
          std::min<std::size_t>(std::size_t{1} << (attempt - 1), 30));
        std::cerr << "Upload attempt " << attempt << " failed for s3://"
                  << bucket_ << '/' << object_key << ": " << last_error
                  << "; retrying in " << delay.count() << " seconds\n";
        std::this_thread::sleep_for(delay);
      }
    }
    throw std::runtime_error("Could not upload '" + local_path.string() +
                             "' to s3://" + bucket_ + '/' + object_key +
                             " after " + std::to_string(upload_attempts_) +
                             " attempts: " + last_error);
  }

private:
  minio::creds::StaticProvider provider_;
  minio::s3::BaseUrl base_url_;
  minio::s3::Client client_;
  std::string bucket_;
  std::size_t upload_attempts_;
};

}  // namespace orbit
