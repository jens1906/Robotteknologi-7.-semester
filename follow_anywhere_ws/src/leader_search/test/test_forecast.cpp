// Forecast: the belief predicted ahead on the coarse grid.
#include "test_util.hpp"

namespace leader_search {
namespace test {
namespace {

double slot_mass(const Forecast& fc, int k) {
  double s = 0;
  for (int c = 0; c < fc.grid().N; ++c) s += fc.slot(k)[c];
  return s;
}

Vec2 slot_mean(const Forecast& fc, int k) {
  double s = 0, x = 0, y = 0;
  for (int c = 0; c < fc.grid().N; ++c) {
    const double b = fc.slot(k)[c];
    s += b;
    x += b * fc.grid().centre(c).x;
    y += b * fc.grid().centre(c).y;
  }
  return {float(x / s), float(y / s)};
}

// Conserved up to what leaves the coarse window: the stay/move model's spread per second is about
// s r_c, so by 8 s a little mass reaches the edge.
TEST(Forecast, ConservesMassInOpenSpace) {
  Params p = quiet_params();
  p.s_min = 0.1f;
  Rig r(p);
  r.set_occ({});
  r.seed(track_at(0.25f, 0.25f, 0.2f, 0.1f));  // slow: stays inside the window over the horizon
  r.forecast(Pose2{}, 0.0f);
  ASSERT_TRUE(r.fc.ready());
  for (int k = 0; k <= r.fc.steps(); ++k)
    EXPECT_NEAR(slot_mass(r.fc, k), 1.0, k <= 4 ? 1e-5 : 1e-3) << "slot " << k;
}

TEST(Forecast, MeanMovesAtSpeedAlongHeading) {
  for (float theta : {0.0f, kPi / 2, -3 * kPi / 4}) {
    Params p = quiet_params();
    p.sigma_h = 0.0f;
    p.window_cells = 40;  // room for 4 s at 1 m/s
    Rig r(p);
    r.set_occ({});
    const float s = 1.0f;
    r.seed(track_at(0.25f, 0.25f, s * std::cos(theta), s * std::sin(theta)));
    r.forecast(Pose2{}, 0.0f);
    const Vec2 m0 = slot_mean(r.fc, 0);
    for (int k = 1; k <= 4; ++k) {
      const Vec2 mk = slot_mean(r.fc, k);
      const float t = k * r.fc.dt();
      EXPECT_NEAR(mk.x, m0.x + s * t * std::cos(theta), 0.25f) << "theta " << theta << " k " << k;
      EXPECT_NEAR(mk.y, m0.y + s * t * std::sin(theta), 0.25f) << "theta " << theta << " k " << k;
    }
  }
}

// The moving leader's peak follows the constant-velocity line. (With the stopped state on, the
// marginal's peak is the stop point once enough mass has stopped there: correct, but not this test.)
TEST(Forecast, CorridorPeakOnConstantVelocityLine) {
  for (float s : {0.6f, 1.0f}) {
    Params p = quiet_params();
    p.sigma_h = 0.2f;  // little heading diffusion: a clear peak
    Rig r(p);
    r.set_occ(corridor_cells(r.g.W));
    r.seed(track_at(-3.75f, 0.25f, s, 0));
    r.forecast(Pose2{}, 0.0f);
    const Grid& cg = r.fc.grid();
    for (int k = 1; k <= 5; ++k) {
      int peak = 0;
      for (int c = 0; c < cg.N; ++c)
        if (r.fc.slot(k)[c] > r.fc.slot(k)[peak]) peak = c;
      const float cv_x = -3.75f + s * k * r.fc.dt();
      EXPECT_LE(std::fabs(cg.centre(peak).x - cv_x), cg.r) << "s " << s << " k " << k;
      EXPECT_LE(std::fabs(cg.centre(peak).y - 0.25f), cg.r) << "s " << s << " k " << k;
    }
  }
}

TEST(Forecast, StoppedLeaderDoesNotMix) {
  Params p = test_params();
  p.p_stop0 = 1.0f;
  p.lambda_go = 0.0f;
  Rig r(p);
  r.set_occ({});
  r.seed(track_at(2.25f, 0.25f, 0.2f, 0.0f));  // above v_stop, all mass stopped
  r.forecast(Pose2{}, 0.0f);
  EXPECT_FLOAT_EQ(r.fc.mixing_speed(), 0.0f);
  for (int c = 0; c < r.fc.grid().N; ++c) EXPECT_FLOAT_EQ(r.fc.slot(8)[c], r.fc.slot(0)[c]);
}

// Spread over ticks: the readable forecast stays the old one until the new one is complete.
TEST(Forecast, AdvancesInStepsAndSwapsWhenComplete) {
  Params p = quiet_params();
  p.forecast_steps = 4;
  Rig r(p);
  r.set_occ({});
  r.seed(track_at(0.25f, 0.25f, 1.0f, 0));
  r.forecast(Pose2{}, 0.0f);
  EXPECT_FLOAT_EQ(r.fc.t0(), 0.0f);
  r.fc.begin(r.bel, r.occ, Pose2{}, 0.5f);
  r.fc.advance(2);
  EXPECT_TRUE(r.fc.running());
  EXPECT_FLOAT_EQ(r.fc.t0(), 0.0f);  // still the first
  r.fc.advance(2);
  EXPECT_FALSE(r.fc.running());
  EXPECT_FLOAT_EQ(r.fc.t0(), 0.5f);
  EXPECT_EQ(r.fc.slot_at(0.5f), 0);
  EXPECT_EQ(r.fc.slot_at(2.4f), 2);
  EXPECT_EQ(r.fc.slot_at(100.0f), 4);
}

}  // namespace
}  // namespace test
}  // namespace leader_search
