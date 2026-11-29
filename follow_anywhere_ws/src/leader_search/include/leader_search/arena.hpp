// Fixed-size storage. Every buffer of the search core is carved from one Arena in init(); after
// that nothing allocates. Components carve their buffers in a `carve(Arena&)` method that is run
// twice: first on a counting arena (sizes only, null pointers), then on the real one.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>

namespace leader_search {

// Non-owning view of n contiguous T (std::span is C++20).
template <class T>
struct Span {
  T* p = nullptr;
  int32_t n = 0;
  T& operator[](int32_t i) const { return p[i]; }
  T* data() const { return p; }
  int32_t size() const { return n; }
  T* begin() const { return p; }
  T* end() const { return p + n; }
  void fill(const T& v) const { std::fill(p, p + n, v); }
};

class Arena {
 public:
  static constexpr size_t kAlign = 64;

  // Counting arena: alloc() returns null spans and only adds up the bytes.
  Arena() = default;
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;

  // Allocates `bytes` (from a counting pass) and starts carving from it. False when out of memory.
  bool reserve(size_t bytes) {
    mem_.reset(new (std::nothrow) unsigned char[bytes + kAlign]);
    if (!mem_) return false;
    size_ = bytes + kAlign;
    const auto base = reinterpret_cast<uintptr_t>(mem_.get());
    base_ = reinterpret_cast<unsigned char*>((base + kAlign - 1) & ~uintptr_t(kAlign - 1));
    used_ = 0;
    return true;
  }

  template <class T>
  Span<T> alloc(size_t n) {
    const size_t bytes = (n * sizeof(T) + kAlign - 1) & ~(kAlign - 1);
    Span<T> s{base_ ? reinterpret_cast<T*>(base_ + used_) : nullptr, static_cast<int32_t>(n)};
    used_ += bytes;
    return s;
  }

  size_t used() const { return used_; }    // bytes carved so far
  size_t bytes() const { return size_; }   // bytes allocated (0 for a counting arena)
  bool counting() const { return base_ == nullptr; }

 private:
  std::unique_ptr<unsigned char[]> mem_;
  unsigned char* base_ = nullptr;
  size_t used_ = 0, size_ = 0;
};

}  // namespace leader_search
