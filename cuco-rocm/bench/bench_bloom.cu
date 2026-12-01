/*
 * Copyright 2026, rocm-cuda-compat contributors.
 * Licensed under the Apache License, Version 2.0 (see LICENSE).
 */

//! bench_bloom — throughput benchmark for cuco::bloom_filter (default policy,
//! pow2-masked block selection) and cuco::static_set.
//!
//! Reports Mkeys/s for insert and probe at a few filter sizes. Run on any
//! AMD GPU: `bench_bloom [device_id]`. Timed with hipEvent — measures kernel
//! time only, host-side key generation excluded from the reported rate.
//!
//! The key-index math (mask vs modulo) is the variable this bench exists to
//! observe: compare against the pre-optimization code by checking out the
//! parent commit and rebuilding. Expect insert/probe rates to rise by roughly
//! the per-key cost of (k+1) software 64-bit divides on this arch.

#include "cuco/bloom_filter.cuh"
#include "cuco/static_set.cuh"

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdint>
#include <vector>
#include <random>

namespace {

void check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP error %s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
  }
}

double ms_between(hipEvent_t a, hipEvent_t b) {
  float ms = 0.f;
  check(hipEventSynchronize(b), "synchronize");
  check(hipEventElapsedTime(&ms, a, b), "elapsed");
  return static_cast<double>(ms);
}

}  // namespace

int main(int argc, char** argv) {
  int device = argc > 1 ? std::atoi(argv[1]) : 0;
  check(hipSetDevice(device), "set device");

  hipDeviceProp_t prop{};
  check(hipGetDeviceProperties(&prop, device), "props");
  std::printf("device: %s (%s)\n", prop.name, prop.gcnArchName);

  constexpr std::size_t N = 8u << 20;  // 8M keys

  // Distinct keys; the low bit pattern spreads across blocks under xxhash.
  std::vector<std::uint64_t> keys(N);
  std::mt19937_64 rng(42);
  for (auto& k : keys) k = rng();

  std::uint64_t* d_keys = nullptr;
  check(hipMalloc(&d_keys, keys.size() * sizeof(std::uint64_t)), "malloc keys");
  check(hipMemcpy(d_keys, keys.data(), keys.size() * sizeof(std::uint64_t),
                  hipMemcpyHostToDevice), "memcpy keys");
  bool* d_out = nullptr;
  check(hipMalloc(&d_out, N * sizeof(bool)), "malloc out");

  hipEvent_t t0, t1;
  check(hipEventCreate(&t0), "create t0");
  check(hipEventCreate(&t1), "create t1");

  const std::size_t sizes[] = {1u << 20, 1u << 23};  // blocks: small, large
  for (std::size_t num_blocks : sizes) {
    {
      cuco::bloom_filter<std::uint64_t> bf(num_blocks);
      check(hipEventRecord(t0), "record");
      bf.add_async(d_keys, d_keys + N, 0);
      check(hipEventRecord(t1), "record");
      double ms = ms_between(t0, t1);
      std::printf("bloom  blocks=%zu insert: %8.2f ms  %7.1f Mkeys/s\n",
                  num_blocks, ms, N / ms / 1000.0);

      check(hipEventRecord(t0), "record");
      bf.contains_async(d_keys, d_keys + N, d_out, 0);
      check(hipEventRecord(t1), "record");
      ms = ms_between(t0, t1);
      std::printf("bloom  blocks=%zu probe : %8.2f ms  %7.1f Mkeys/s\n",
                  num_blocks, ms, N / ms / 1000.0);

      // Sanity: every inserted key must probe true. (uint8_t, not bool:
      // vector<bool> is bit-packed and has no .data().)
      std::vector<std::uint8_t> out(N);
      check(hipMemcpy(out.data(), d_out, N * sizeof(bool),
                      hipMemcpyDeviceToHost), "memcpy out");
      std::size_t missing = 0;
      for (std::size_t i = 0; i < N; ++i) missing += !out[i];
      std::printf("bloom  blocks=%zu false-negatives: %zu (must be 0)\n",
                  num_blocks, missing);
      if (missing != 0) { std::fprintf(stderr, "FAIL: bloom lost keys\n"); return 1; }
    }
    {
      // static_set at a load factor a caller would actually use.
      std::size_t cap = N + N / 2;  // non-power-of-two on purpose: exercises rounding
      cuco::static_set<std::uint64_t> ss(cuco::extent<std::size_t>(cap),
                                         cuco::empty_key<std::uint64_t>{~0ull});
      check(hipEventRecord(t0), "record");
      ss.insert_async(d_keys, d_keys + N, 0);
      check(hipEventRecord(t1), "record");
      double ms = ms_between(t0, t1);
      std::printf("set    capacity=%zu insert: %8.2f ms  %7.1f Mkeys/s\n",
                  cap, ms, N / ms / 1000.0);

      check(hipEventRecord(t0), "record");
      ss.contains_async(d_keys, d_keys + N, d_out, 0);
      check(hipEventRecord(t1), "record");
      ms = ms_between(t0, t1);
      std::printf("set    capacity=%zu probe : %8.2f ms  %7.1f Mkeys/s\n",
                  cap, ms, N / ms / 1000.0);

      std::vector<std::uint8_t> out(N);
      check(hipMemcpy(out.data(), d_out, N * sizeof(bool),
                      hipMemcpyDeviceToHost), "memcpy out");
      std::size_t missing = 0;
      for (std::size_t i = 0; i < N; ++i) missing += !out[i];
      std::printf("set    capacity=%zu false-negatives: %zu (must be 0)\n",
                  cap, missing);
      if (missing != 0) { std::fprintf(stderr, "FAIL: set lost keys\n"); return 1; }
    }
  }

  hipFree(d_keys);
  hipFree(d_out);
  std::printf("bench passed\n");
  return 0;
}
