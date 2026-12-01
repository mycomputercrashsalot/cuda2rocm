/*
 * Copyright 2026, rocm-cuda-compat contributors.
 * Licensed under the Apache License, Version 2.0 (see LICENSE).
 */

//! @file
//! cuco::bloom_filter — GPU blocked Bloom filter for ROCm/HIP.
//!
//! Matches the cuco::bloom_filter API used by Sirius:
//!   bloom_filter<KeyT, Extent, Scope, Policy, Allocator>
//!
//! Implementation: blocked Bloom filter with k hash functions per key.
//! Each block is `words_per_block * sizeof(word_type)` bytes.
//! Insert: atomicOr on the bit array. Probe: read + AND.
//!
//! Index math: words_per_block is a template parameter (compile-time block
//! geometry), so the compiler strength-reduces the in-block bit index into
//! shifts/ANDs instead of runtime divides. Block selection masks when the
//! policy opts in via `pow2_blocks` (the constructor rounds the block count
//! up to a power of two); spec-bound policies like arrow_filter_policy keep
//! the exact `% num_blocks`. GPUs have no hardware integer divide — the
//! modulo was the dominant per-key cost outside the atomics.

#pragma once

#include "cuco/bloom_filter_policies.cuh"
#include "cuco/extent.cuh"
#include "cuco/hash_functions.cuh"

#include <hip/hip_runtime.h>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace cuco {

// --- Device kernels (must be at namespace scope, not inside the class) ---

namespace detail {

template <typename WordT, std::size_t WPB, bool Pow2, typename Policy, typename KeyT, typename InputIt>
__global__ void bloom_add_kernel(WordT* bits, std::size_t block_count,
                                 std::size_t block_reducer,
                                 Policy policy, InputIt keys, std::size_t n) {
  std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;

  constexpr std::size_t bits_per_word = sizeof(WordT) * 8;
  constexpr std::size_t bits_per_block = WPB * bits_per_word;

  KeyT key = keys[idx];
  std::uint64_t hashes[16]; // max k=16
  std::size_t k = policy.num_hash_functions();
  // Runtime guard: assert is a no-op under NDEBUG, but a k>16 would overflow
  // the stack buffer. Cap at 16 rather than crashing.
  if (k > 16) k = 16;
  policy.hash(key, hashes, k);

  // block_reducer == SIZE_MAX is the sentinel for "could not round to a
  // power of two" (extent near SIZE_MAX): fall back to the modulo. The
  // normal pow2 path is one AND; the spec-exact policies always modulo.
  std::size_t block_idx = (Pow2 && block_reducer != SIZE_MAX)
                            ? (hashes[0] & block_reducer)
                            : (hashes[0] % block_count);
  WordT* block = bits + block_idx * WPB;

  #pragma unroll
  for (std::size_t i = 0; i < 16; ++i) {
    if (i >= k) break;
    std::size_t bit_idx = hashes[i] % bits_per_block;
    std::size_t word_idx = bit_idx / bits_per_word;
    std::size_t bit_offset = bit_idx % bits_per_word;
    atomicOr(&block[word_idx], WordT{1} << bit_offset);
  }
}

template <typename WordT, std::size_t WPB, bool Pow2, typename Policy, typename KeyT, typename InputIt, typename OutputIt>
__global__ void bloom_probe_kernel(WordT const* bits, std::size_t block_count,
                                   std::size_t block_reducer,
                                   Policy policy, InputIt keys, std::size_t n,
                                   OutputIt out) {
  std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;

  constexpr std::size_t bits_per_word = sizeof(WordT) * 8;
  constexpr std::size_t bits_per_block = WPB * bits_per_word;

  KeyT key = keys[idx];
  std::uint64_t hashes[16];
  std::size_t k = policy.num_hash_functions();
  if (k > 16) k = 16;  // runtime guard (assert is no-op under NDEBUG)
  policy.hash(key, hashes, k);

  // block_reducer == SIZE_MAX is the sentinel for "could not round to a
  // power of two" (extent near SIZE_MAX): fall back to the modulo. The
  // normal pow2 path is one AND; the spec-exact policies always modulo.
  std::size_t block_idx = (Pow2 && block_reducer != SIZE_MAX)
                            ? (hashes[0] & block_reducer)
                            : (hashes[0] % block_count);
  WordT const* block = bits + block_idx * WPB;

  bool found = true;
  #pragma unroll
  for (std::size_t i = 0; i < 16; ++i) {
    if (i >= k) break;
    if (!found) break;
    std::size_t bit_idx = hashes[i] % bits_per_block;
    std::size_t word_idx = bit_idx / bits_per_word;
    std::size_t bit_offset = bit_idx % bits_per_word;
    if (!(block[word_idx] & (WordT{1} << bit_offset))) {
      found = false;
    }
  }
  out[idx] = found;
}

}  // namespace detail

template <typename KeyT,
          typename Extent = extent<std::size_t>,
          int Scope = 0,  // cuda::thread_scope_system (ignored on HIP)
          typename Policy = default_filter_policy<>,
          typename Allocator = dummy_allocator>
class bloom_filter {
 public:
  using key_type = KeyT;
  using word_type = typename Policy::word_type;
  using extent_type = Extent;
  using policy_type = Policy;
  using allocator_type = Allocator;

  static constexpr std::size_t words_per_block = Policy::words_per_block;
  static constexpr std::size_t bits_per_word = sizeof(word_type) * 8;
  static constexpr std::size_t bits_per_block = words_per_block * bits_per_word;

  /// Constructor: allocates `num_blocks * words_per_block * sizeof(word_type)` bytes.
  __host__ bloom_filter(Extent block_extent, Policy policy = {}, int = {},
                        Allocator alloc = {}, hipStream_t stream = 0)
    : block_extent_(static_cast<std::size_t>(block_extent)),
      policy_(policy),
      last_stream_(stream) {
    (void)alloc; // Allocator accepted for API compat, hipMalloc used
    if (block_extent_ == 0) {
      throw std::runtime_error("cuco::bloom_filter: block_extent must be greater than 0");
    }
    // pow2 opt-in: round the block count up so kernels mask instead of
    // modulo. The rounding is invisible to callers — block_extent() keeps
    // reporting the requested count, and the extra blocks are allocated
    // but only ever partially reached (a lower effective load factor).
    if constexpr (pow2_optin()) {
      alloc_blocks_ = round_up_pow2(block_extent_);
      // round_up_pow2 returns the input unchanged when rounding would
      // overflow (non-pow2 near SIZE_MAX) — mask only a true power of two,
      // and signal the fallback with the SIZE_MAX sentinel.
      if ((alloc_blocks_ & (alloc_blocks_ - 1)) == 0) {
        block_reducer_ = alloc_blocks_ - 1;
      } else {
        block_reducer_ = SIZE_MAX;  // sentinel: kernels take the modulo path
      }
    } else {
      alloc_blocks_ = block_extent_;
      block_reducer_ = SIZE_MAX;    // spec-exact: always the modulo path
    }
    // Overflow-safe byte count: alloc_blocks_ * words_per_block * sizeof(word_type)
    // can wrap size_t for a caller-supplied block_extent near SIZE_MAX, yielding
    // a small hipMalloc while kernels index the full range → OOB device
    // reads/writes. Reject before allocating if the product overflows.
    if (alloc_blocks_ != 0 && words_per_block > SIZE_MAX / alloc_blocks_) {
      throw std::runtime_error("cuco::bloom_filter: block_extent * words_per_block overflows size_t");
    }
    std::size_t words_total = alloc_blocks_ * words_per_block;
    if (words_total != 0 && sizeof(word_type) > SIZE_MAX / words_total) {
      throw std::runtime_error("cuco::bloom_filter: words_total * sizeof(word_type) overflows size_t");
    }
    std::size_t bytes = words_total * sizeof(word_type);
    if (hipMalloc(&bits_, bytes) != hipSuccess) {
      throw std::runtime_error("cuco::bloom_filter: hipMalloc failed");
    }
    if (hipMemsetAsync(bits_, 0, bytes, stream) != hipSuccess) {
      hipFree(bits_);
      bits_ = nullptr;
      throw std::runtime_error("cuco::bloom_filter: hipMemsetAsync failed");
    }
  }

  __host__ ~bloom_filter() {
    if (bits_) {
      // Sync ALL device work before freeing — hipFree does NOT sync non-default
      // streams, and the filter may have been used on multiple streams. Using
      // hipDeviceSynchronize (instead of just last_stream_) guarantees no async
      // kernel is still reading/writing bits_ when we free it.
      hipDeviceSynchronize();
      hipFree(bits_);
    }
  }

  // Non-copyable, non-movable (owns device memory)
  bloom_filter(bloom_filter const&) = delete;
  bloom_filter& operator=(bloom_filter const&) = delete;

  /// Number of blocks requested (the caller-visible extent; with pow2_blocks
  /// the allocation may be rounded up — see the policy trait).
  __host__ __device__ std::size_t block_extent() const { return block_extent_; }

  /// Pointer to the device bit array.
  __host__ __device__ word_type* data() { return bits_; }
  __host__ __device__ word_type const* data() const { return bits_; }

  /// Async insert a range of keys.
  template <typename InputIt>
  __host__ void add_async(InputIt first, InputIt last, hipStream_t stream) {
    last_stream_ = stream;
    auto n = static_cast<std::size_t>(last - first);
    if (n == 0) return;
    std::size_t block = 256;
    std::size_t grid = (n + block - 1) / block;
    detail::bloom_add_kernel<word_type, words_per_block, pow2_optin(), Policy, KeyT, InputIt>
      <<<grid, block, 0, stream>>>(bits_, alloc_blocks_, block_reducer_, policy_, first, n);
    if (hipGetLastError() != hipSuccess) {
      throw std::runtime_error("cuco::bloom_filter: add_async kernel launch failed");
    }
  }

  /// Async probe: write `true`/`false` for each key.
  template <typename InputIt, typename OutputIt>
  __host__ void contains_async(InputIt first, InputIt last, OutputIt out, hipStream_t stream) {
    last_stream_ = stream;
    auto n = static_cast<std::size_t>(last - first);
    if (n == 0) return;
    std::size_t block = 256;
    std::size_t grid = (n + block - 1) / block;
    detail::bloom_probe_kernel<word_type, words_per_block, pow2_optin(), Policy, KeyT, InputIt, OutputIt>
      <<<grid, block, 0, stream>>>(bits_, alloc_blocks_, block_reducer_, policy_, first, n, out);
    if (hipGetLastError() != hipSuccess) {
      throw std::runtime_error("cuco::bloom_filter: contains_async kernel launch failed");
    }
  }

 private:
  /// Policy opt-in read. Unknown/custom policies without the trait default
  /// to the spec-exact modulo path — opt-in, never opt-out.
  static constexpr bool pow2_optin() {
    return Policy::pow2_blocks; // requires the trait; both repo policies define it
  }

  /// Smallest power of two >= v. C++20 <bit> bit_ceil equivalent (C++17-safe).
  static std::size_t round_up_pow2(std::size_t v) {
    if (v <= 1) return 1;
    // Already a power of two: return unchanged (bit_ceil semantics).
    if ((v & (v - 1)) == 0) return v;
    std::size_t r = 1;
    while (r < v && r != 0) r <<= 1; // r==0 => shifted out: v > SIZE_MAX/2+1
    if (r == 0) return v;            // cannot round without overflow: keep exact
    return r;
  }

  word_type* bits_{nullptr};
  std::size_t block_extent_{};   // caller-requested extent (API-visible)
  std::size_t alloc_blocks_{};   // blocks actually allocated
  std::size_t block_reducer_{};  // mask (pow2) or divisor (spec-exact)
  Policy policy_{};
  hipStream_t last_stream_{0};
};

}  // namespace cuco
