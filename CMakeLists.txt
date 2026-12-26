cmake_minimum_required(VERSION 3.14...3.31)

project(orbit
  VERSION 0.1.0
  DESCRIPTION "Orbit-window HMC (apogee windows) with a hybrid NUTS warmup"
  LANGUAGES CXX
)

option(ORBIT_BUILD_EXAMPLES "Build the examples" ON)
option(ORBIT_BUILD_EXPERIMENTS "Build the experiment driver (needs HDF5)" ON)
option(ORBIT_S3 "Let orbit-experiment upload its output to S3 (minio-cpp)" OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(FetchContent)

## Eigen
FetchContent_Declare(
    eigen
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
    GIT_TAG        5.0.1
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(eigen)

## dylib
FetchContent_Declare(
    dylib
    GIT_REPOSITORY https://github.com/martin-olivier/dylib.git
    GIT_TAG        v3.0.1
)
FetchContent_MakeAvailable(dylib)

## mcmcpp (BridgeStan wrapper, RNG, Welford, windowed adaptation)
FetchContent_Declare(
    mcmcpp
    GIT_REPOSITORY https://github.com/roualdes/mcmcpp.git
    GIT_TAG        a53be58fdfed0109bee684f33ac9b10d1f0e8b45
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(mcmcpp)

## CLI11
FetchContent_Declare(cli11
    GIT_REPOSITORY https://github.com/CLIUtils/CLI11.git
    GIT_TAG        v2.5.0
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(cli11)

## JSON
FetchContent_Declare(json
    URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
)
FetchContent_MakeAvailable(json)

# orbit
add_library(orbit INTERFACE)
target_include_directories(orbit INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(orbit INTERFACE mcmcpp dylib Eigen3::Eigen nlohmann_json::nlohmann_json)

## Examples
if (ORBIT_BUILD_EXAMPLES)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/examples")
endif()

## Experiments
if (ORBIT_BUILD_EXPERIMENTS)
  set(HIGHFIVE_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(HIGHFIVE_UNIT_TESTS OFF CACHE BOOL "" FORCE)
  set(HIGHFIVE_BUILD_DOCS OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(
      highfive
      GIT_REPOSITORY "https://github.com/highfive-devs/highfive"
      GIT_TAG        v3.3.0
      GIT_SHALLOW    TRUE
  )
  FetchContent_MakeAvailable(highfive)

  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/experiments")
endif()
