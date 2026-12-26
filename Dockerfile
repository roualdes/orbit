# syntax=docker/dockerfile:1

# Image for running orbit-experiment jobs on TIDE (see orbit-tide.yaml).
# Adapted from klhr's Dockerfile. Jobs upload their output to TIDE's S3
# (orbit-experiment --s3-bucket, built with -DORBIT_S3=ON).
#
#   docker buildx build --platform linux/amd64 -t ghcr.io/roualdes/orbit:tide --push .
#
# Every stan/<name>.stan is compiled, and each needs stan/<name>.json.

# builder
FROM debian:trixie-slim AS builder

ENV DEBIAN_FRONTEND=noninteractive

# v2.9.0 is the first release with bs_param_initialize, which orbit needs.
ARG BRIDGESTAN_TAG=v2.9.0
ARG BUILD_JOBS=4
# Every TIDE node (Intel, checked 2026-12-25) has AVX2, FMA3 and AVX-512;
# orbit-tide.yaml also requires AVX2 and FMA3. Use x86-64 for a generic image.
ARG MARCH=x86-64-v3

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        bash \
        build-essential \
        ca-certificates \
        cmake \
        git \
        libhdf5-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN git clone \
        --recurse-submodules \
        --shallow-submodules \
        --depth=1 \
        --branch="${BRIDGESTAN_TAG}" \
        https://github.com/roualdes/bridgestan.git \
        /app/bridgestan

# Models first, so changing orbit's code does not recompile them. BridgeStan
# builds without BRIDGESTAN_AD_HESSIAN by default, which the ODE models
# (Lotka-Volterra) need, and orbit uses only gradients.
COPY stan/*.stan stan/*.json /app/orbit/stan/

# BridgeStan's Makefile reads make/local if it exists; the directory is not
# in the repository.
RUN set -eux; \
    mkdir -p /app/bridgestan/make; \
    echo "CXXFLAGS += -march=${MARCH}" > /app/bridgestan/make/local; \
    targets=""; \
    for f in /app/orbit/stan/*.stan; do \
        m="${f%.stan}"; \
        test -f "${m}.json" || { echo "Missing data file ${m}.json" >&2; exit 1; }; \
        targets="${targets} ${m}_model.so"; \
    done; \
    make -C /app/bridgestan -j"${BUILD_JOBS}" ${targets}

# Collect BridgeStan's matching TBB runtime library.
RUN set -eux; \
    mkdir -p /opt/orbit-runtime/lib; \
    tbb_library="$(find \
        /app/bridgestan/stan/lib/stan_math/lib \
        \( -type f -o -type l \) \
        -name 'libtbb.so.2' \
        -print \
        -quit)"; \
    test -n "${tbb_library}"; \
    echo "Using BridgeStan TBB library: ${tbb_library}"; \
    cp -L "${tbb_library}" /opt/orbit-runtime/lib/libtbb.so.2

COPY . /app/orbit

RUN cmake \
        -S /app/orbit \
        -B /app/orbit/build \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_FLAGS="-march=${MARCH}" \
        -DORBIT_BUILD_EXAMPLES=OFF \
        -DORBIT_BUILD_EXPERIMENTS=ON \
        -DORBIT_S3=ON

# orbit-reference runs the long Stan chains for reference moments
# (reference/make_posteriordb_references.sh), also worth running on TIDE.
RUN cmake \
        --build /app/orbit/build \
        --target orbit-experiment orbit-reference \
        --parallel "${BUILD_JOBS}"

RUN set -eux; \
    mkdir -p /opt/orbit/bin; \
    cp /app/orbit/build/experiments/orbit-experiment /opt/orbit/bin/; \
    cp /app/orbit/build/experiments/orbit-reference /opt/orbit/bin/; \
    test -x /opt/orbit/bin/orbit-experiment; \
    test -x /opt/orbit/bin/orbit-reference


# runtime
FROM debian:trixie-slim AS runtime

LABEL org.opencontainers.image.source="https://github.com/roualdes/orbit"

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        libhdf5-310 \
        libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

# orbit-experiment looks models up as ./stan/<name>_model.so and reference
# moments as ./reference/<name>.json, so jobs run from /app/orbit.
WORKDIR /app/orbit

COPY --from=builder \
    /opt/orbit/bin/orbit-experiment \
    /opt/orbit/bin/orbit-reference \
    /usr/local/bin/

COPY --from=builder \
    /app/orbit/stan/ \
    /app/orbit/stan/

COPY --from=builder \
    /app/orbit/reference/ \
    /app/orbit/reference/

COPY --from=builder \
    /app/orbit/experiments/ \
    /app/orbit/experiments/

COPY --from=builder \
    /opt/orbit-runtime/lib/libtbb.so.2 \
    /usr/local/lib/libtbb.so.2

RUN ldconfig

RUN set -eux; \
    for file in /usr/local/bin/orbit-experiment /usr/local/bin/orbit-reference /app/orbit/stan/*_model.so; do \
        echo "Checking ${file}"; \
        ldd "${file}"; \
        if ldd "${file}" | grep -q "not found"; then \
            echo "Missing shared-library dependency for ${file}" >&2; \
            exit 1; \
        fi; \
    done

RUN chmod -R a+rX /app/orbit/stan /app/orbit/reference \
    && mkdir -p /app/orbit/output \
    && chown 10001:10001 /app/orbit/output

# Safe default for standalone container execution.
USER 10001:10001

ENTRYPOINT ["/usr/local/bin/orbit-experiment"]
