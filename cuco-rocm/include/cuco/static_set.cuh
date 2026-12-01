/*
 * Copyright 2026, rocm-cuda-compat contributors.
 * Licensed under the Apache License, Version 2.0 (see LICENSE).
 */

//! @file
//! cuco::static_set — GPU open-addressing hash set for ROCm/HIP.
//!
//! Matches the cuco::static_set API used by Sirius.

#pragma once

#include "cuco/extent.cuh"
#include "cuco/hash_functions.cuh"
#include "cuco/operator.hpp"
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace cuco {

/// Sentinel wrapper for empty keys.
template <typename KeyT>
struct empty_key {
  KeyT value;
  __host__ __device__ empty_key(KeyT v) : value(v) {}
  __host__ __device__ operator KeyT() const { return value; }
};

/// Double hashing probe strategy.
template <int CgSize, typename Hash>
struct double_hashing {
  Hash hash_;
  __host__ __device__ double_hashing() = default;

  template <typename KeyT>
  __host__ __device__ std::size_t operator()(KeyT const& key, std::size_t probe) const {
    std::uint64_t h = hash_(key);
    std::uint64_t h1 = h;
    std::uint64_t h2 = (h >> 32) | 1;  // ensure non-zero stride
    return static_cast<std::size_t>((h1 + probe * h2));
  }
};

// contains_t and contains are defined in operator.hpp

namespace detail {

template <typename KeyT>
__global__ void fill_empty_key_kernel(KeyT* slots, KeyT empty, std::size_t n) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    slots[i] = empty;
  }
}

template <typename KeyT, typename Hash, typename InputIt>
__global__ void set_insert_kernel(KeyT* slots, std::size_t capacity,
                                   std::size_t capacity_mask,
                                   KeyT empty_key, Hash hash,
                                   InputIt keys, std::size_t n) {
  std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;

  KeyT key = keys[idx];
  for (std::size_t probe = 0; probe < capacity; ++probe) {
    // capacity_mask == SIZE_MAX means the capacity is NOT a power of two:
    // fall back to the (slow, software-divide) modulo. The set rounds its
    // capacity up to a power of two at construction, so the mask path is
    // the normal one — one AND per probe step instead of a 64-bit divide.
    std::size_t slot_idx = (capacity_mask == SIZE_MAX)
                             ? hash(key, probe) % capacity
                             : (hash(key, probe) & capacity_mask);
    KeyT old = atomicCAS(&slots[slot_idx], empty_key, key);
    if (old == empty_key || old == key) return;
  }
}

template <typename KeyT, typename Hash, typename InputIt, typename OutputIt>
__global__ void set_probe_kernel(KeyT const* slots, std::size_t capacity,
                                   std::size_t capacity_mask,
                                   KeyT empty_key, Hash hash,
                                   InputIt keys, std::size_t n, OutputIt out) {
  std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;

  KeyT key = keys[idx];
  bool found = false;
  for (std::size_t probe = 0; probe < capacity; ++probe) {
    std::size_t slot_idx = (capacity_mask == SIZE_MAX)
                             ? hash(key, probe) % capacity
                             : (hash(key, probe) & capacity_mask);
    KeyT slot = slots[slot_idx];
    if (slot == key) { found = true; break; }
    if (slot == empty_key) break;
  }
  out[idx] = found;
}

}  // namespace detail

/// Lightweight view for probing (device-constructible).
template <typename KeyT, typename Hash>
struct set_ref {
  KeyT const* slots;
  std::size_t capacity;
  /// SIZE_MAX => capacity is not a power of two: use the modulo path.
  /// Any other value is capacity-1: mask slot indices with it (one AND per
  /// probe instead of a software 64-bit divide). static_set fills this in
  /// when it hands out refs; a hand-built ref defaults to the safe path.
  std::size_t capacity_mask = SIZE_MAX;
  KeyT empty_key;
  Hash hash;

  __host__ __device__ bool operator()(KeyT const& key) const {
    for (std::size_t probe = 0; probe < capacity; ++probe) {
      std::size_t idx = (capacity_mask == SIZE_MAX)
                          ? hash(key, probe) % capacity
                          : (hash(key, probe) & capacity_mask);
      KeyT slot = slots[idx];
      if (slot == key) return true;
      if (slot == empty_key) return false;
    }
    return false;
  }

  /// Alias matching the real cuco::static_set_ref API. Sirius calls
  /// `set.contains(key)` inside device kernels
  /// (sirius_dynamic_in_list_filter.cu); without this the ROCm port fails to
  /// compile when SIRIUS_ENABLE_CUCO=ON.
  __host__ __device__ bool contains(KeyT const& key) const {
    return operator()(key);
  }
};

/// static_set_ref — NVIDIA cuco API used by hipDF's groupby/hash helpers.cuh.
/// The real NVIDIA cuco has a 6-template-param static_set_ref:
///   <KeyT, Scope, Comparator, ProbingScheme, Storage, Op>
/// hipDF instantiates this with specific types. We provide a compatible shim
/// that accepts 6 params but delegates to the 2-param set_ref (ignoring the
/// extra params via a variadic pack). The key API hipDF uses is operator()
/// (probe) and contains().
template <typename KeyT, int Scope = 0, typename Comparator = void,
          typename ProbingScheme = void, typename Storage = void,
          typename Op = void>
struct static_set_ref : set_ref<KeyT, double_hashing<1, default_hash_function<KeyT>>> {
  using base_type = set_ref<KeyT, double_hashing<1, default_hash_function<KeyT>>>;
  using base_type::base_type;
  using base_type::operator();
  using base_type::contains;
};

/// GPU open-addressing hash set.
template <typename KeyT,
          typename Extent = extent<std::size_t>,
          int Scope = 0,
          typename Pred = cuco::dummy_allocator,
          typename Hash = double_hashing<1, default_hash_function<KeyT>>,
          typename Allocator = cuco::dummy_allocator>
class static_set {
 public:
  using key_type = KeyT;
  using extent_type = Extent;
  using hasher_type = Hash;
  using allocator_type = Allocator;

  __host__ static_set(Extent capacity, empty_key<KeyT> empty, Pred = {}, int = {},
                      int = {}, Allocator alloc = {}, hipStream_t stream = 0)
    : capacity_(static_cast<std::size_t>(capacity)),
      empty_key_(empty.value),
      hash_{},
      last_stream_(stream) {
    (void)alloc; // Allocator accepted for API compat, hipMalloc used
    if (capacity_ == 0) {
      throw std::runtime_error("cuco::static_set: capacity must be greater than 0");
    }
    // Round the ALLOCATED capacity up to a power of two so kernels and refs
    // mask slot indices (one AND) instead of a software 64-bit divide per
    // probe step. capacity() keeps reporting the requested value; the extra
    // slots hold the empty key and only lower the load factor. A capacity
    // too large to round (near SIZE_MAX) keeps the exact modulo path.
    alloc_capacity_ = round_up_pow2(capacity_);
    // The mask is only valid when the allocation is a true power of two —
    // round_up_pow2 returns the input unchanged when rounding would overflow
    // (a non-pow2 near SIZE_MAX), and masking with that would misroute
    // probes. Detect the actual shape, not the rounding intent.
    if ((alloc_capacity_ & (alloc_capacity_ - 1)) == 0) {
      capacity_mask_ = alloc_capacity_ - 1;
    } else {
      capacity_mask_ = SIZE_MAX;  // cannot round: spec-exact modulo path
    }
    // Overflow-safe byte count: alloc_capacity_ * sizeof(KeyT) can wrap size_t
    // for a caller-supplied capacity near SIZE_MAX, yielding a small hipMalloc
    // while kernels index the full range → OOB device access.
    if (alloc_capacity_ != 0 && sizeof(KeyT) > SIZE_MAX / alloc_capacity_) {
      throw std::runtime_error("cuco::static_set: capacity * sizeof(KeyT) overflows size_t");
    }
    std::size_t bytes = alloc_capacity_ * sizeof(KeyT);
    if (hipMalloc(&slots_, bytes) != hipSuccess) {
      throw std::runtime_error("cuco::static_set: hipMalloc failed");
    }
    // Fill all slots with the empty key on the caller's stream. Launch enough
    // threads to cover the capacity — previously <<<1,1>>> only filled slot 0.
    std::size_t block = 256;
    std::size_t grid = (alloc_capacity_ + block - 1) / block;
    if (grid == 0) grid = 1;
    detail::fill_empty_key_kernel<KeyT><<<grid, block, 0, stream>>>(slots_, empty_key_, alloc_capacity_);
    if (hipGetLastError() != hipSuccess) {
      hipFree(slots_);
      slots_ = nullptr;
      throw std::runtime_error("cuco::static_set: fill_empty_key_kernel launch failed");
    }
  }

  __host__ ~static_set() {
    if (slots_) {
      // Sync ALL device work before freeing — hipFree does NOT sync non-default
      // streams, and the set may have been used on multiple streams (insert on
      // one, probe on another). hipDeviceSynchronize guarantees no async kernel
      // is still accessing slots_ when we free it.
      hipDeviceSynchronize();
      hipFree(slots_);
    }
  }

  static_set(static_set const&) = delete;
  static_set& operator=(static_set const&) = delete;

  __host__ __device__ std::size_t capacity() const { return capacity_; }
  __host__ __device__ KeyT* data() { return slots_; }
  __host__ __device__ KeyT const* data() const { return slots_; }

  /// Async insert a range of keys.
  template <typename InputIt>
  __host__ void insert_async(InputIt first, InputIt last, hipStream_t stream) {
    last_stream_ = stream;
    auto n = static_cast<std::size_t>(last - first);
    if (n == 0) return;
    std::size_t block = 256;
    std::size_t grid = (n + block - 1) / block;
    detail::set_insert_kernel<KeyT, Hash, InputIt>
      <<<grid, block, 0, stream>>>(slots_, alloc_capacity_, capacity_mask_, empty_key_, hash_, first, n);
  }

  /// Async probe: write `true`/`false` for each key. Tracks the stream so the
  /// destructor can sync it before freeing slots_ (hipFree does NOT sync
  /// non-default streams). Without this, a probe issued on a non-default
  /// stream that is still in flight when the set is destroyed would read
  /// freed memory.
  template <typename InputIt, typename OutputIt>
  __host__ void contains_async(InputIt first, InputIt last, OutputIt out, hipStream_t stream) {
    last_stream_ = stream;
    auto n = static_cast<std::size_t>(last - first);
    if (n == 0) return;
    std::size_t block = 256;
    std::size_t grid = (n + block - 1) / block;
    detail::set_probe_kernel<KeyT, Hash, InputIt, OutputIt>
      <<<grid, block, 0, stream>>>(slots_, alloc_capacity_, capacity_mask_, empty_key_, hash_, first, n, out);
  }

  /// Returns a reference object for contains queries.
  __host__ __device__ set_ref<KeyT, Hash> ref(contains_t) const {
    return set_ref<KeyT, Hash>{slots_, alloc_capacity_, capacity_mask_, empty_key_, hash_};
  }

 private:
  /// Smallest power of two >= v; returns v unchanged if v is already a
  /// power of two, and returns v (not 0) when rounding would overflow —
  /// the caller detects that as "cannot round" and keeps the modulo path.
  static std::size_t round_up_pow2(std::size_t v) {
    if (v <= 1) return 1;
    if ((v & (v - 1)) == 0) return v;
    std::size_t r = 1;
    while (r < v && r != 0) r <<= 1;
    return r == 0 ? v : r;
  }

  KeyT* slots_{nullptr};
  std::size_t capacity_{};        // requested capacity (API-visible)
  std::size_t alloc_capacity_{};  // allocated slots (power of two when possible)
  std::size_t capacity_mask_{};   // alloc_capacity_-1, or SIZE_MAX => modulo path
  KeyT empty_key_{};
  Hash hash_{};
  hipStream_t last_stream_{0};  // tracked for destructor sync
};

}  // namespace cuco
