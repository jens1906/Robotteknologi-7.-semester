// Occupancy of the window from the lidar (log-odds evidence grid), and the directed edge mask of
// the leader's motion graph.
#pragma once

#include "leader_search/arena.hpp"
#include "leader_search/grid.hpp"

namespace leader_search {

class OccupancyMap {
 public:
  void carve(const Grid& g, Arena& a);
  void configure(const Params& p);
  void reset();  // all unknown (log-odds 0), all edges closed
  void close_edges();

  // Bayesian occupancy update from one scan (inverse sensor model, one update per cell and scan):
  // a cell a beam ends in gets l_hit, cells it passes through l_miss, the rest decay toward 0.
  // A beam without a return marks free space only out to occ_free_inf (0: none).
  // Skips a scan with the same nonzero seq as the last one unless force. Null: no update.
  void rasterize(const Pose2& robot, const ScanView* scan, bool force = false);
  // Returns within radius of p (odom) are no hits (the beam is free up to them) in the following
  // rasterize() calls; radius 0 turns it off.
  void set_exclusion(Vec2 p, float radius) {
    excl_ = p;
    excl_r2_ = radius * radius;
  }
  // Back to unknown: every cell whose centre is within radius of p.
  void clear_disc(Vec2 p, float radius);
  // Window moved by (dx, dy) whole cells: new(x, y) = old(x + dx, y + dy); new cells unknown.
  void shift(int dx, int dy);
  // Coarse copy of a finer map: a coarse cell is occupied when at least 2 of the fine cells whose
  // centres fall in it are (walls one fine cell thick stay closed, one-cell doors stay open).
  void downsample(const OccupancyMap& fine);
  // Edge mask of the cells in region (elsewhere it keeps its last value).
  void build_edges(const CellBox& region);
  void build_edges() { build_edges(g_->full()); }

  bool occupied(int32_t c) const { return occ_[c] == kOccupied; }
  // Changes whenever the occupancy values change (consumers cache what they derive from them).
  uint64_t version() const { return version_; }
  const uint8_t* values() const { return occ_.data(); }  // kFree / kOccupied / kUnknown, N
  const float* log_odds() const { return lodds_.data(); }
  uint8_t open(int32_t c) const { return static_cast<uint8_t>(open32_[pad_ + c]); }  // bit h: (c, h)
  // Leave bits of c that are real exits (an occupied cell has none: its mass drains).
  uint8_t leaves(int32_t c) const { return occupied(c) ? 0 : g_->leave[c]; }
  // The same masks as 32-bit words (cell 0; padded by W + 1 closed cells before and after, so
  // offset reads of the edge rows stay in bounds), and per cell 1 / (open headings) and whether
  // any is open. Kept with the edge mask by build_edges(); for the vectorised belief passes.
  const int32_t* open32() const { return open32_.data() + pad_; }
  const int32_t* leave32() const { return leave32_.data() + pad_; }
  const float* inv_open() const { return inv_open_.data(); }
  const float* has_open() const { return has_open_.data(); }
  const Grid& grid() const { return *g_; }

  // Debug: N*8 kEdge* values expanded from the bit masks.
  void expand_edges(uint8_t* out) const;
  // Debug: replace the occupancy (N kFree / kOccupied / kUnknown values) and rebuild the edges.
  void set(const uint8_t* occ);

 private:
  uint8_t classify(float l) const {
    return l > l_occ_ ? kOccupied : (l < l_free_ ? kFree : kUnknown);
  }

  const Grid* g_ = nullptr;
  float l_hit_ = 0.0f, l_miss_ = 0.0f, l_min_ = 0.0f, l_max_ = 0.0f, l_occ_ = 0.0f,
        l_free_ = 0.0f, decay_ = 1.0f, free_inf_ = 0.0f;
  int32_t stride_ = 1;
  Vec2 excl_;
  float excl_r2_ = 0.0f;
  uint32_t last_seq_ = 0;
  uint64_t version_ = 0;
  Span<float> lodds_;
  void set_edges(int32_t c, uint8_t open);
  int32_t pad_ = 0;
  Span<uint8_t> occ_, scratch_;
  Span<int32_t> open32_, leave32_;
  Span<float> inv_open_, has_open_;
};

}  // namespace leader_search
