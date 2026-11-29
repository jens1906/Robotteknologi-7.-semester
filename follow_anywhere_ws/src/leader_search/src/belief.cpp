#include "leader_search/belief.hpp"

namespace leader_search {
namespace {

// Bit h of a mask as 0.0f / 1.0f: masks multiply, so the loops have no branches and no
// conditional loads (both stop GCC from vectorising).
inline float bitf(int32_t m, int h) { return static_cast<float>((m >> h) & 1); }

}  // namespace

// Constants of one predict substep (spec Predict, step 2).
struct BeliefFilter::TickConst {
  float q;              // heading diffusion q
  float pm[kHeadings];  // p_m(h) = s*dt_s / L(h)
  float a;              // a = lambda_stop*dt_s (moving -> stopped)
  float g;              // g = lambda_go*dt_s (stopped -> moving, split over the open headings)
};

void BeliefFilter::carve(const Grid& g, Arena& a) {
  g_ = &g;
  mv_.carve(g.N, g.W + 1, a);  // padded: move pulls from the neighbour rows
  st_.carve(g.N, 0, a);
  row_a_ = a.alloc<float>(g.W);
  row_b_ = a.alloc<float>(g.W);
}

void BeliefFilter::reset() {
  mv_.clear();
  st_.clear();
  s_ = oow_ = dropped_ = 0.0f;
}

int BeliefFilter::substeps(float dt) const {
  return std::max(1, static_cast<int>(std::ceil(s_ * dt / g_->r)));
}

float BeliefFilter::cell_mass(int32_t c) const {
  float sum = st_.front().at(c);
  for (int h = 0; h < kHeadings; ++h) sum += mv_.front().at(c, h);
  return sum;
}

void BeliefFilter::marginal(float* out) const {
  const int N = g_->N;
  std::copy(st_.front().plane(0), st_.front().plane(0) + N, out);
  for (int h = 0; h < kHeadings; ++h) {
    const float* b = mv_.front().plane(h);
    for (int c = 0; c < N; ++c) out[c] += b[c];
  }
}

float BeliefFilter::max_cell_mass() const {
  float best = 0.0f;
  float* sum = row_a_.data();
  const HeadingField& mv = mv_.front();
  const float* st = st_.front().plane(0);
  g_->for_rows(g_->region(support()), [&](int y, int xa, int xb) {
    const int o = y * g_->W;
    for (int x = xa; x <= xb; ++x) sum[x] = st[o + x];
    for (int h = 0; h < kHeadings; ++h) {
      const float* b = mv.plane(h) + o;
      for (int x = xa; x <= xb; ++x) sum[x] += b[x];
    }
    for (int x = xa; x <= xb; ++x) best = std::max(best, sum[x]);
  });
  return best;
}

void BeliefFilter::acc_row(BoxAcc* acc, const float* sum, int xa, int xb, int y) {
  int lo = -1, hi = -1;
  for (int x = xa; x <= xb; ++x)
    if (sum[x] > 0.0f) {
      if (lo < 0) lo = x;
      hi = x;
    }
  if (lo < 0) return;
  acc->add(lo, y);
  acc->add(hi, y);
}

// Support boxes of the front buffers from their values (after whole-buffer writes).
void BeliefFilter::boxes_from_values() {
  BoxAcc ab, as;
  for (int c = 0; c < g_->N; ++c) {
    const int x = c % g_->W, y = c / g_->W;
    if (mv_.front().nonzero(c)) ab.add(x, y);
    if (st_.front().nonzero(c)) as.add(x, y);
  }
  mv_.front().box = ab.box();
  st_.front().box = as.box();
}

// ------------------------------------------------------------------------------------------------
// Seed (spec "On loss")

void BeliefFilter::seed(const TrackInit& t, Vec2 p, const OccupancyMap& occ,
                        const float* geodesic) {
  const Grid& G = *g_;
  const float r = G.r;
  // s = clamp(|v|, s_min, s_max), theta = atan2(v_y, v_x).
  const float vn = std::hypot(t.v.x, t.v.y);
  s_ = std::min(std::max(vn, p_->s_min), p_->s_max);
  const float theta = std::atan2(t.v.y, t.v.x);
  float wh[kHeadings], whs = 0.0f;
  for (int h = 0; h < kHeadings; ++h) {
    const float d = wrap(h * kDTheta - theta);
    wh[h] = vn > 1e-3f ? std::exp(-d * d / (2.0f * p_->sigma_theta0 * p_->sigma_theta0)) : 1.0f;
    whs += wh[h];
  }
  // N(c; p, Sigma + r^2 I). Cells the leader reaches from p only by going around a wall get no
  // mass (deviation: otherwise the Gaussian spills through walls, and mass behind a wall is never
  // observed and never decays): geodesic distance vs the straight line.
  const float a = t.cov[0] + r * r, b = 0.5f * (t.cov[1] + t.cov[2]), d = t.cov[3] + r * r;
  const float det = std::max(a * d - b * b, 1e-9f);
  const float ia = d / det, ib = -b / det, id = a / det;
  float* scratch = st_.back().plane(0);
  float gs = 0.0f;
  for (int c = 0; c < G.N; ++c) {
    const Vec2 q = G.centre(c);
    const float ex = q.x - p.x, ey = q.y - p.y;
    float g = std::exp(-0.5f * (ia * ex * ex + 2.0f * ib * ex * ey + id * ey * ey));
    if (occ.occupied(c) || !G.inside[c]) g = 0.0f;                  // not in walls or off the window
    if (!(geodesic[c] <= 1.1f * std::hypot(ex, ey) + r)) g = 0.0f;  // only around a wall
    scratch[c] = g;
    gs += g;
  }
  if (!(gs > 0.0f)) {  // degenerate: everything on the free cell nearest p (not in a wall)
    std::fill(scratch, scratch + G.N, 0.0f);
    int32_t best = G.cell_of(p);
    float bd = kInf;
    for (int c = 0; c < G.N; ++c) {
      if (occ.occupied(c) || !G.inside[c]) continue;
      const float e = dist(G.centre(c), p);
      if (e < bd) bd = e, best = c;
    }
    scratch[best] = 1.0f;
    gs = 1.0f;
  }
  const float ps = !p_->stopped_enabled ? 0.0f : (vn < p_->v_stop ? 0.5f : p_->p_stop0);
  HeadingField& mv = mv_.front();
  CellField& st = st_.front();
  for (int c = 0; c < G.N; ++c) {
    const float g = scratch[c] / gs;
    for (int h = 0; h < kHeadings; ++h) mv.at(c, h) = cut((1.0f - ps) * g * wh[h] / whs);
    st.at(c) = cut(ps * g);
  }
  std::fill(scratch, scratch + G.N, 0.0f);
  boxes_from_values();
  mv_.back().box = st_.back().box = CellBox{};  // reset() cleared the other buffers
  oow_ = 0.0f;
}

float seed_reach(const TrackInit& t, float r) {
  const float a = t.cov[0] + r * r, b = 0.5f * (t.cov[1] + t.cov[2]), d = t.cov[3] + r * r;
  const float sigma_max = std::sqrt(0.5f * (a + d) + std::hypot(0.5f * (a - d), b));
  return 1.1f * 5.0f * sigma_max + r;
}

void BeliefFilter::load_from(const BeliefFilter& src) {
  const Grid& G = *g_;
  const Grid& S = *src.g_;
  mv_.clear();
  st_.clear();
  s_ = src.s_;
  oow_ = src.oow_;
  dropped_ = 0.0f;
  last_total_ = 1.0f;
  HeadingField& mv = mv_.front();
  CellField& st = st_.front();
  const HeadingField& smv = src.mv_.front();
  const CellField& sst = src.st_.front();
  BoxAcc ab, as;
  S.for_box(S.region(src.support()), [&](int c, int, int) {
    const float sp = sst.at(c);
    float sum = sp;
    for (int h = 0; h < kHeadings; ++h) sum += smv.at(c, h);
    if (sum == 0.0f) return;
    const int d = G.cell_of(S.centre(c));
    if (d < 0) {
      oow_ += sum;
      return;
    }
    for (int h = 0; h < kHeadings; ++h) mv.at(d, h) += smv.at(c, h);
    st.at(d) += sp;
    if (sum - sp != 0.0f) ab.add(d % G.W, d / G.W);
    if (sp != 0.0f) as.add(d % G.W, d / G.W);
  });
  mv.box = ab.box();
  st.box = as.box();
}

// ------------------------------------------------------------------------------------------------
// Window shift (spec tick 1). Pull: new(x, y) = old(x + dx, y + dy).

void BeliefFilter::shift(int dx, int dy) {
  const Grid& G = *g_;
  const int W = G.W;
  const HeadingField& mv = mv_.front();
  const CellField& st = st_.front();
  HeadingField& mv2 = mv_.back();
  CellField& st2 = st_.back();
  // Reduction in natural order over the supports: old cells that leave the window.
  const CellBox old = G.region(support());
  G.for_box(old, [&](int c, int x, int y) {
    if (!G.in_window(x - dx, y - dy)) oow_ += cell_mass(c);
  });
  // New cells that can hold mass (the old support moved by -d) plus stale data in the write side.
  CellBox moved = old;
  if (!moved.empty()) {
    moved = CellBox{std::max(0, old.x0 - dx), std::max(0, old.y0 - dy),
                    std::min(W - 1, old.x1 - dx), std::min(W - 1, old.y1 - dy)};
  }
  const CellBox reg = G.region(unite(moved, unite(mv2.box, st2.box)));
  BoxAcc acc_b, acc_s;
  float* sum_b = row_a_.data();
  float* sum_s = row_b_.data();
  G.for_rows(reg, [&](int y, int xa, int xb) {
    // Cells whose source (x + dx, y + dy) is inside the window: one run of the row.
    const int sy = y + dy;
    int va = xa, vb = xa - 1;
    if (sy >= 0 && sy < W) {
      va = std::max(xa, G.row_lo[sy] - dx);
      vb = std::min(xb, G.row_hi[sy] - dx);
    }
    const int o = y * W;
    for (int x = xa; x <= xb; ++x) sum_b[x] = 0.0f;
    for (int h = 0; h < kHeadings; ++h) {
      float* out = mv2.plane(h) + o;
      for (int x = xa; x <= xb; ++x) out[x] = 0.0f;
      if (va <= vb) {
        const float* in = mv.plane(h) + sy * W + dx;
        for (int x = va; x <= vb; ++x) out[x] = in[x], sum_b[x] += in[x];
      }
    }
    float* sout = st2.plane(0) + o;
    for (int x = xa; x <= xb; ++x) sout[x] = 0.0f, sum_s[x] = 0.0f;
    if (va <= vb) {
      const float* in = st.plane(0) + sy * W + dx;
      for (int x = va; x <= vb; ++x) sout[x] = in[x], sum_s[x] = in[x];
    }
    acc_row(&acc_b, sum_b, xa, xb, y);
    acc_row(&acc_s, sum_s, xa, xb, y);
  });
  const CellBox old_b = mv.box, old_s = st.box;
  mv2.box = acc_b.box();
  st2.box = acc_s.box();
  mv_.swap();
  st_.swap();
  // The other side still holds the old window's values inside the old supports.
  mv_.back().box = G.skips ? old_b : G.full();
  st_.back().box = G.skips ? old_s : G.full();
}

// ------------------------------------------------------------------------------------------------
// Predict (spec tick 2-4): n_sub substeps of heading diffusion + move.

void BeliefFilter::predict(float dt, const OccupancyMap& occ, StageTimer* timer) {
  const int n_sub = substeps(dt);
  const float dts = dt / n_sub;
  const float r = g_->r;
  TickConst k;
  k.q = std::min(0.25f, p_->sigma_h * p_->sigma_h * dts / (2.0f * kDTheta * kDTheta));
  for (int h = 0; h < kHeadings; ++h) {
    const float L = (h % 2 == 0) ? r : r * std::sqrt(2.0f);
    k.pm[h] = std::min(1.0f, s_ * dts / L);
  }
  k.a = p_->stopped_enabled ? std::min(1.0f, p_->lambda_stop * dts) : 0.0f;
  k.g = p_->stopped_enabled ? std::min(1.0f, p_->lambda_go * dts) : 0.0f;
  const bool redirect = p_->blocked_mode == BlockedMode::REDIRECT;
  for (int i = 0; i < n_sub; ++i) {
    if (timer) timer->begin();
    heading_diffusion(k);
    if (timer) timer->end(kStDiffuse);
    if (redirect) {
      move<true>(k, occ);
    } else {
      move<false>(k, occ);
    }
    if (timer) timer->end(kStMove);
  }
}

// b'(c,h) = (1-2q) b(c,h) + q b(c,h-1) + q b(c,h+1): three planes per output plane. Runs over the
// front support and the back's stale box.
void BeliefFilter::heading_diffusion(const TickConst& k) {
  const Grid& G = *g_;
  const HeadingField& in = mv_.front();
  HeadingField& outf = mv_.back();
  const float qs = 1.0f - 2.0f * k.q, q = k.q;
  float* __restrict sum = row_a_.data();
  BoxAcc acc;
  G.for_rows(G.region(mv_.stale_union()), [&](int y, int xa, int xb) {
    const int o = y * G.W;
    for (int x = xa; x <= xb; ++x) sum[x] = 0.0f;
    for (int h = 0; h < kHeadings; ++h) {
      const float* b = in.plane(h) + o;
      const float* bp = in.plane(hm1(h)) + o;
      const float* bn = in.plane(hp1(h)) + o;
      float* __restrict out = outf.plane(h) + o;
      for (int x = xa; x <= xb; ++x) {
        const float v = qs * b[x] + q * bp[x] + q * bn[x];
        out[x] = v;
        sum[x] += v;
      }
    }
    acc_row(&acc, sum, xa, xb, y);
  });
  outf.box = acc.box();
  mv_.swap();
}

// Move (pull): with bm = (1-a) b' (a = stop fraction),
//   b''(c,h) = (1-p_m) bm(c,h) + p_m bm(c-d(h),h) open(c-d(h),h) + redirect + go share of stopped.
// REDIRECT pulls p_m bm(c,g) from closed g = h-+1 into open h, split over g's open neighbours.
// stopped''(c) = (1-g) stopped(c) + a sum_h b'(c,h).
// b(c - d(h), h) is plane h at offset -d(h); padding and the closed edges off the square make the
// window border need no special case.
template <bool kRedirect>
void BeliefFilter::move(const TickConst& k, const OccupancyMap& occ) {
  account_blocked<kRedirect>(k, occ);
  const Grid& G = *g_;
  const int W = G.W;
  const float keep = 1.0f - k.a, tail = p_->tail_cut, g = k.g, ka = k.a;
  const HeadingField& mf = mv_.front();
  HeadingField& mb = mv_.back();
  const float* stf = st_.front().plane(0);
  float* stb = st_.back().plane(0);
  int off[kHeadings];
  for (int h = 0; h < kHeadings; ++h) off[h] = kDY[h] * W + kDX[h];
  float* __restrict sum_b = row_a_.data();
  float* __restrict sum_s = row_b_.data();

  // Reach one cell (pulls from c - d(h)); also clear the stale write boxes.
  const CellBox reg = G.region(unite(unite(G.expand(mf.box, 1), st_.front().box),
                                     unite(mb.box, st_.back().box)));
  BoxAcc acc_b, acc_s;
  G.for_rows(reg, [&](int y, int xa, int xb) {
    const int o = y * W;
    const int32_t* em = occ.open32() + o;
    const int32_t* lv = occ.leave32() + o;
    const float* inv_open = occ.inv_open() + o;
    const float* has_open = occ.has_open() + o;
    const float* st = stf + o;
    for (int x = xa; x <= xb; ++x) sum_b[x] = 0.0f;
    for (int h = 0; h < kHeadings; ++h) {
      const float* b = mf.plane(h) + o;
      const float* src = b - off[h];         // b(c - d(h), h)
      const int32_t* esrc = em - off[h];     // edge (c - d(h), h)
      float* __restrict out = mb.plane(h) + o;
      const float stay = 1.0f - k.pm[h], pull = k.pm[h] * keep;
      if (!kRedirect) {
        for (int x = xa; x <= xb; ++x) {
          float v = stay * (keep * b[x]);
          v += bitf(esrc[x], h) * (pull * src[x]);
          v += bitf(em[x], h) * ((g * inv_open[x]) * st[x]);
          v = v < tail ? 0.0f : v;
          out[x] = v;
          sum_b[x] += v;
        }
      } else {
        const int g1 = hm1(h), g2 = hp1(h);
        const float* b1 = mf.plane(g1) + o;
        const float* b2 = mf.plane(g2) + o;
        const float w1 = k.pm[g1] * keep, w2 = k.pm[g2] * keep;
        for (int x = xa; x <= xb; ++x) {
          const int32_t e = em[x], l = lv[x];
          const float op = bitf(e, h);
          // From closed, non-leaving g = h -+ 1 into open h, split over g's open neighbours.
          const float r1 = op * (1.0f - bitf(e, g1)) * (1.0f - bitf(l, g1)) /
                           std::max(1.0f, bitf(e, hm1(g1)) + bitf(e, hp1(g1)));
          const float r2 = op * (1.0f - bitf(e, g2)) * (1.0f - bitf(l, g2)) /
                           std::max(1.0f, bitf(e, hm1(g2)) + bitf(e, hp1(g2)));
          float v = stay * (keep * b[x]);
          v += bitf(esrc[x], h) * (pull * src[x]);
          v += r1 * (w1 * b1[x]) + r2 * (w2 * b2[x]);
          v += op * ((g * inv_open[x]) * st[x]);
          v = v < tail ? 0.0f : v;
          out[x] = v;
          sum_b[x] += v;
        }
      }
    }
    acc_row(&acc_b, sum_b, xa, xb, y);
    // stopped'' = (1 - g) stopped + a sum_h b'   (g = 0 where no heading is open)
    const float *p0 = mf.plane(0) + o, *p1 = mf.plane(1) + o, *p2 = mf.plane(2) + o,
                *p3 = mf.plane(3) + o, *p4 = mf.plane(4) + o, *p5 = mf.plane(5) + o,
                *p6 = mf.plane(6) + o, *p7 = mf.plane(7) + o;
    float* __restrict sout = stb + o;
    for (int x = xa; x <= xb; ++x) {
      const float bs = ((p0[x] + p4[x]) + (p1[x] + p5[x])) + ((p2[x] + p6[x]) + (p3[x] + p7[x]));
      float v = (1.0f - g * has_open[x]) * st[x] + ka * bs;
      v = v < tail ? 0.0f : v;
      sout[x] = v;
      sum_s[x] = v;
    }
    acc_row(&acc_s, sum_s, xa, xb, y);
  });
  mb.box = acc_b.box();
  st_.back().box = acc_s.box();
  mv_.swap();
  st_.swap();
}

// Accounting for move (natural order of rows, cells with mass): mass on a closed edge leaves the
// window (out_of_window) or, unless REDIRECT has an open h+-1 for it, is dropped.
template <bool kRedirect>
void BeliefFilter::account_blocked(const TickConst& k, const OccupancyMap& occ) {
  const Grid& G = *g_;
  const float keep = 1.0f - k.a;
  const HeadingField& mv = mv_.front();
  float* __restrict out_row = row_a_.data();
  float* __restrict drop_row = row_b_.data();
  G.for_rows(G.region(mv.box), [&](int y, int xa, int xb) {
    const int o = y * G.W;
    const int32_t* em = occ.open32() + o;
    const int32_t* lv = occ.leave32() + o;
    for (int x = xa; x <= xb; ++x) out_row[x] = drop_row[x] = 0.0f;
    for (int h = 0; h < kHeadings; ++h) {
      const float* b = mv.plane(h) + o;
      const float w = k.pm[h] * keep;
      for (int x = xa; x <= xb; ++x) {
        const float m = (1.0f - bitf(em[x], h)) * (w * b[x]);  // on a closed edge
        const float leaves = bitf(lv[x], h);
        const float drops =
            kRedirect ? (bitf(em[x], hm1(h)) + bitf(em[x], hp1(h)) == 0.0f ? 1.0f : 0.0f) : 1.0f;
        out_row[x] += leaves * m;
        drop_row[x] += (1.0f - leaves) * drops * m;
      }
    }
    for (int x = xa; x <= xb; ++x) oow_ += out_row[x], dropped_ += drop_row[x];
  });
}

// ------------------------------------------------------------------------------------------------
// Observe + normalise (spec tick 5 + 6) in one write pass: seen cells without a re-ID match are
// scaled by (1 - p_d[range bin]); then b, stopped and out_of_window are divided by their total
// (reduction in natural order of rows). normalise = false (tests): only the factor.

void BeliefFilter::observe_normalise(const CameraModel* cam, bool normalise) {
  const Grid& G = *g_;
  const int W = G.W;
  const uint8_t* seen = cam ? cam->seen() : nullptr;
  const float* miss = cam ? cam->miss_factor() : nullptr;
  float* __restrict fac = row_b_.data();
  float* __restrict sum = row_a_.data();
  auto factors = [&](int o, int xa, int xb) {  // 1 - p_d per cell of the row (1: not seen)
    if (seen) {
      for (int x = xa; x <= xb; ++x) fac[x] = miss[seen[o + x]];
    } else {
      for (int x = xa; x <= xb; ++x) fac[x] = 1.0f;
    }
  };
  const HeadingField& mv = mv_.front();
  const float* st = st_.front().plane(0);
  float total = oow_;
  if (normalise) {
    G.for_rows(G.region(mv.box), [&](int y, int xa, int xb) {
      const int o = y * W;
      factors(o, xa, xb);
      for (int x = xa; x <= xb; ++x) sum[x] = 0.0f;
      for (int h = 0; h < kHeadings; ++h) {
        const float* b = mv.plane(h) + o;
        for (int x = xa; x <= xb; ++x) sum[x] += b[x] * fac[x];
      }
      for (int x = xa; x <= xb; ++x) total += sum[x];
    });
    G.for_rows(G.region(st_.front().box), [&](int y, int xa, int xb) {
      const int o = y * W;
      factors(o, xa, xb);
      for (int x = xa; x <= xb; ++x) total += st[o + x] * fac[x];
    });
    last_total_ = total;
  }
  const bool scale = normalise && total > 0.0f && std::isfinite(total);
  const float inv = scale ? 1.0f / total : 1.0f;
  HeadingField& mb = mv_.back();
  float* stb = st_.back().plane(0);
  BoxAcc acc_b, acc_s;
  G.for_rows(G.region(unite(mv_.stale_union(), st_.stale_union())), [&](int y, int xa, int xb) {
    const int o = y * W;
    factors(o, xa, xb);
    for (int x = xa; x <= xb; ++x) sum[x] = 0.0f;
    for (int h = 0; h < kHeadings; ++h) {
      const float* b = mv.plane(h) + o;
      float* __restrict out = mb.plane(h) + o;
      for (int x = xa; x <= xb; ++x) {
        const float v = b[x] * fac[x] * inv;
        out[x] = v;
        sum[x] += v;
      }
    }
    acc_row(&acc_b, sum, xa, xb, y);
    float* __restrict sout = stb + o;
    for (int x = xa; x <= xb; ++x) {
      const float v = st[o + x] * fac[x] * inv;
      sout[x] = v;
      sum[x] = v;
    }
    acc_row(&acc_s, sum, xa, xb, y);
  });
  mb.box = acc_b.box();
  st_.back().box = acc_s.box();
  if (scale) oow_ /= total;
  mv_.swap();
  st_.swap();
}

}  // namespace leader_search
