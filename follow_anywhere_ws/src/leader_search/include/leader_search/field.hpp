// Per-cell probability buffers with a support box, and ping-pong double buffering.
//
// Layout: structure of arrays. A field of L lanes per cell is L planes of N cells (plane l holds
// lane l of every cell, row by row). The belief passes run along rows of a plane, so the compiler
// vectorises them across cells; a cell's neighbour in direction d is the same plane at a constant
// offset. Planes can be padded by `pad` zero cells before and after, so that offset reads of the
// first and last rows stay in bounds.
#pragma once

#include <utility>

#include "leader_search/arena.hpp"
#include "leader_search/grid.hpp"

namespace leader_search {

template <int L>
struct StateField {
  static constexpr int kLanes = L;
  Span<float> mem;  // L * stride
  int32_t n = 0, pad = 0, stride = 0;
  CellBox box;      // outside it the field is exactly 0

  void carve(int32_t n_cells, int32_t padding, Arena& a) {
    n = n_cells;
    pad = padding;
    stride = n + 2 * pad;
    mem = a.alloc<float>(static_cast<size_t>(L) * stride);
  }
  void clear() {
    mem.fill(0.0f);
    box = CellBox{};
  }
  float* plane(int l) const { return mem.data() + pad + l * stride; }  // cell 0 of lane l
  float& at(int32_t c, int l = 0) const { return plane(l)[c]; }
  bool nonzero(int32_t c) const {
    for (int l = 0; l < L; ++l)
      if (at(c, l) != 0.0f) return true;
    return false;
  }
};

using HeadingField = StateField<kHeadings>;  // moving leader: 8 heading planes
using CellField = StateField<1>;             // stopped leader: one plane

// Two buffers of F: passes read front() and write back(), then swap(). The back buffer keeps its
// stale values inside its own box, which the next pass writing it has to cover.
template <class F>
class DoubleBuffered {
 public:
  void carve(int32_t n_cells, int32_t pad, Arena& a) {
    buf_[0].carve(n_cells, pad, a);
    buf_[1].carve(n_cells, pad, a);
  }
  void clear() {
    buf_[0].clear();
    buf_[1].clear();
  }
  F& front() { return buf_[i_]; }
  F& back() { return buf_[i_ ^ 1]; }
  const F& front() const { return buf_[i_]; }
  const F& back() const { return buf_[i_ ^ 1]; }
  void swap() { i_ ^= 1; }
  // Region a pass that writes back() must visit: front()'s support plus back()'s stale box.
  CellBox stale_union() const { return unite(front().box, back().box); }

 private:
  F buf_[2];
  int i_ = 0;
};

}  // namespace leader_search
