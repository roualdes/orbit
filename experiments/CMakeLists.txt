add_executable(orbit-experiment experiment.cpp)
target_link_libraries(orbit-experiment PRIVATE
                              orbit
                              HighFive::HighFive
                              CLI11::CLI11
                              nlohmann_json::nlohmann_json
)
target_compile_options(orbit-experiment PRIVATE -Wall -Wextra)

## minio-cpp, for --s3-bucket (TIDE). As in klhr: use an install that
## CMAKE_PREFIX_PATH points at, else download the pinned prebuilt release.
if (ORBIT_S3)
  set(MINIO_CPP_VERSION 1.0.0)
  find_package(miniocpp CONFIG QUIET)
  if (NOT miniocpp_FOUND)
    if (CMAKE_SYSTEM_NAME STREQUAL "Darwin")
      set(_minio_os macos)
    elseif (CMAKE_SYSTEM_NAME STREQUAL "Linux")
      set(_minio_os linux)
    else()
      message(FATAL_ERROR "No prebuilt minio-cpp for ${CMAKE_SYSTEM_NAME}; set CMAKE_PREFIX_PATH to a minio-cpp install")
    endif()
    if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
      set(_minio_arch arm64)
    elseif (CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
      set(_minio_arch amd64)
    else()
      message(FATAL_ERROR "No prebuilt minio-cpp for ${CMAKE_SYSTEM_PROCESSOR}; set CMAKE_PREFIX_PATH to a minio-cpp install")
    endif()
    set(_minio_sha256_macos-arm64 c5184b743b44d5944b53373eaa05c63c55b17eb26b7045d5c687c77e994c251c)
    set(_minio_sha256_macos-amd64 9f7c8f1c17174c61073ebddd29191bb1769d6a6bbea497249281e06637b9e994)
    set(_minio_sha256_linux-amd64 bf7c87e6a3eb62b565a034c70b389aaf5661dfcfd8c218ca8a13dbc9c6116bd8)
    set(_minio_sha256_linux-arm64 1eac4f5a4abd2acbd8fa0dc507c5d51e32c8b7bf1b3cf1c0e1e2d6f1ce7a0b5d)
    set(_minio_platform ${_minio_os}-${_minio_arch})
    message(STATUS "minio-cpp: downloading prebuilt ${MINIO_CPP_VERSION} for ${_minio_platform}")
    FetchContent_Declare(miniocpp_prebuilt
      URL      https://github.com/minio/minio-cpp/releases/download/v${MINIO_CPP_VERSION}/minio-cpp-${MINIO_CPP_VERSION}-${_minio_platform}.tar.gz
      URL_HASH SHA256=${_minio_sha256_${_minio_platform}}
    )
    # The tarball has no top-level CMakeLists.txt, so this only extracts it.
    FetchContent_MakeAvailable(miniocpp_prebuilt)
    # The bundle carries miniocpp's own dependencies (OpenSSL, zlib, ...),
    # which its config file finds through CMAKE_PREFIX_PATH.
    list(PREPEND CMAKE_PREFIX_PATH "${miniocpp_prebuilt_SOURCE_DIR}")
    find_package(miniocpp CONFIG REQUIRED)
  endif()
endif()

include(GNUInstallDirs)

install(
    TARGETS orbit-experiment
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)

add_executable(orbit-reference reference.cpp)
target_link_libraries(orbit-reference PRIVATE
                              orbit
                              CLI11::CLI11
                              nlohmann_json::nlohmann_json
)
target_compile_options(orbit-reference PRIVATE -Wall -Wextra)

if (ORBIT_S3)
  foreach(_target orbit-experiment orbit-reference)
    target_link_libraries(${_target} PRIVATE miniocpp::miniocpp)
    target_compile_definitions(${_target} PRIVATE ORBIT_S3)
  endforeach()
endif()
