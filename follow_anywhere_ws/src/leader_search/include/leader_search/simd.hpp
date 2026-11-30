// 4-wide SIMD (GCC vector extensions: SSE on x86-64 without -march, NEON on the Jetson). A cell's
// 8 headings are two vectors: lo = h 0..3, hi = h 4..7. Internal to the core.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace leader_search {
namespace simd {

typedef float v4f __attribute__((vector_size(16)));
typedef int32_t v4i __attribute__((vector_size(16)));

inline v4f ld4(const float* p) {
  v4f v;
  std::memcpy(&v, p, sizeof v);
  return v;
}
inline void st4(float* p, v4f v) { std::memcpy(p, &v, sizeof v); }
inline v4f splat(float x) { return v4f{x, x, x, x}; }
inline v4i splat_i(int32_t x) { return v4i{x, x, x, x}; }
inline v4f vmax(v4f a, v4f b) { return a > b ? a : b; }
// b[h-1] and b[h+1] over the 8 headings.
inline v4f prev_lo(v4f lo, v4f hi) { return __builtin_shuffle(hi, lo, v4i{3, 4, 5, 6}); }
inline v4f prev_hi(v4f lo, v4f hi) { return __builtin_shuffle(lo, hi, v4i{3, 4, 5, 6}); }
inline v4f next_lo(v4f lo, v4f hi) { return __builtin_shuffle(lo, hi, v4i{1, 2, 3, 4}); }
inline v4f next_hi(v4f lo, v4f hi) { return __builtin_shuffle(hi, lo, v4i{1, 2, 3, 4}); }
// Lane masks (-1 / 0) of the bits of an 8-bit heading mask.
inline v4i bits_lo(unsigned m) { return (splat_i(int32_t(m)) & v4i{1, 2, 4, 8}) != 0; }
inline v4i bits_hi(unsigned m) { return (splat_i(int32_t(m)) & v4i{16, 32, 64, 128}) != 0; }
inline float hsum(v4f a) { return (a[0] + a[1]) + (a[2] + a[3]); }
inline float hmax(v4f a) { return std::max(std::max(a[0], a[1]), std::max(a[2], a[3])); }
inline bool any_lane(v4i a) { return (a[0] | a[1] | a[2] | a[3]) != 0; }

}  // namespace simd
}  // namespace leader_search
