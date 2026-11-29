// TRACKING / SEARCH / GIVE_UP: the pure state machine, and through SearchFilter.
#include "test_util.hpp"

namespace leader_search {
namespace test {
namespace {

TEST(ModeMachine, LossNeedsGraceTimeAndMisses) {
  const Params p = test_params();
  ModeMachine m;
  m.configure(p);
  m.reset();
  Observation miss;
  EXPECT_EQ(m.tracking_tick(&miss, 1, &miss, 0.2f), LossCause::kNone);  // 1 miss, 0.2 s
  EXPECT_EQ(m.tracking_tick(&miss, 1, &miss, 0.2f), LossCause::kNotMatched);
  EXPECT_NEAR(m.time_since_seen(), 0.4f, 1e-6);
  m.start_search();
  EXPECT_EQ(m.mode(), Mode::SEARCH);
  EXPECT_FLOAT_EQ(m.time_since_loss(), 0.0f);
  EXPECT_TRUE(m.on_match());  // reacquired
  EXPECT_FALSE(m.on_match());  // already tracking
}

TEST(ModeMachine, SilenceIsALoss) {
  const Params p = test_params();
  ModeMachine m;
  m.configure(p);
  m.reset();
  LossCause c = LossCause::kNone;
  int ticks = 0;
  while (c == LossCause::kNone && ticks < 100) c = m.tracking_tick(nullptr, 0, nullptr, 0.1f), ++ticks;
  EXPECT_EQ(c, LossCause::kSilent);
  EXPECT_NEAR(ticks * 0.1f, p.t_silent, 0.051f);
}

TEST(ModeMachine, GiveUpConditions) {
  Params p = test_params();
  ModeMachine m;
  m.configure(p);
  m.start_search();
  EXPECT_FALSE(m.should_give_up(0.5f, 0.0f));
  EXPECT_TRUE(m.should_give_up(p.p_min * 0.5f, 0.0f));    // belief too flat
  EXPECT_TRUE(m.should_give_up(0.5f, p.p_out_max + 0.01f));  // mass left the window
  m.add_search_time(p.t_max + 0.1f);
  EXPECT_TRUE(m.should_give_up(0.5f, 0.0f));
}

TEST(StateMachine, GraceThenSearchThenReacquire) {
  SearchFilter f;
  ASSERT_TRUE(f.init(test_params()));
  Observation hit = seen_at(1.5f, 0, 1.0f, 0), miss;
  EXPECT_EQ(f.step(Pose2{}, nullptr, nullptr, 0, 0.1f).mode, Mode::TRACKING);  // no track yet
  EXPECT_EQ(f.step(Pose2{}, nullptr, &hit, 1, 0.1f).mode, Mode::TRACKING);
  EXPECT_EQ(f.step(Pose2{}, nullptr, &miss, 1, 0.1f).mode, Mode::TRACKING);  // 0.1 s
  EXPECT_EQ(f.step(Pose2{}, nullptr, &miss, 1, 0.1f).mode, Mode::TRACKING);  // 0.2 s
  SearchOutput out = f.step(Pose2{}, nullptr, &miss, 1, 0.1f);              // 0.3 s = t_grace
  EXPECT_EQ(out.mode, Mode::SEARCH);
  EXPECT_EQ(out.lost, LossCause::kNotMatched);
  EXPECT_TRUE(out.path_valid);
  EXPECT_NEAR(out.time_since_loss, 0.3f, 1e-5);  // predicted from the last sighting
  // Catch-up prediction: the belief has moved about 0.3 s * 1 m/s ahead of the sighting.
  EXPECT_NEAR(mean_pos(f).x, 1.8f, 0.15f);
  out = f.step(Pose2{}, nullptr, &hit, 1, 0.1f);
  EXPECT_EQ(out.mode, Mode::TRACKING);
  EXPECT_TRUE(out.reacquired);
  EXPECT_FALSE(out.path_valid);
}

// A slow or stuttering camera is not a loss: ticks without a frame do not count as misses.
TEST(StateMachine, SlowCameraStaysTracking) {
  SearchFilter f;
  ASSERT_TRUE(f.init(test_params()));
  Observation hit = seen_at(1.5f, 0, 0.0f, 0);
  for (int i = 0; i < 40; ++i) {  // 15 Hz ticks, a VISIBLE frame every 0.6 s
    const bool frame = i % 9 == 0;
    const SearchOutput out = f.step(Pose2{}, nullptr, &hit, frame ? 1 : 0, 1.0f / 15);
    EXPECT_EQ(out.mode, Mode::TRACKING) << i;
    EXPECT_EQ(out.lost, LossCause::kNone) << i;
  }
}

// Unmatched frames: perception's lost_duration decides, not the filter's own tick count.
TEST(StateMachine, LostDurationFromPerceptionTriggersSearch) {
  SearchFilter f;
  ASSERT_TRUE(f.init(test_params()));
  Observation hit = seen_at(1.5f, 0, 1.0f, 0), miss;
  f.step(Pose2{}, nullptr, &hit, 1, 0.1f);
  miss.lost_duration = 0.1f;
  EXPECT_EQ(f.step(Pose2{}, nullptr, &miss, 1, 0.1f).mode, Mode::TRACKING);
  // A late frame that perception says has not matched for 0.5 s: SEARCH (second miss in a row).
  miss.lost_duration = 0.5f;
  const SearchOutput out = f.step(Pose2{}, nullptr, &miss, 1, 0.1f);
  EXPECT_EQ(out.mode, Mode::SEARCH);
  EXPECT_EQ(out.lost, LossCause::kNotMatched);
  EXPECT_NEAR(out.lost_after, 0.5f, 1e-6);
  EXPECT_NEAR(out.time_since_loss, 0.5f, 1e-5);  // predicted from the last sighting
}

// 3 Hz camera: one unmatched frame is already past t_grace, but needs n_grace = 2 in a row.
TEST(StateMachine, SingleMissOnSlowCameraIsNotALoss) {
  SearchFilter f;
  ASSERT_TRUE(f.init(test_params()));
  Observation hit = seen_at(1.5f, 0, 1.0f, 0), miss;
  f.step(Pose2{}, nullptr, &hit, 1, 0.33f);
  miss.lost_duration = 0.33f;
  EXPECT_EQ(f.step(Pose2{}, nullptr, &miss, 1, 0.33f).mode, Mode::TRACKING);
  EXPECT_EQ(f.step(Pose2{}, nullptr, &hit, 1, 0.33f).mode, Mode::TRACKING);
  EXPECT_EQ(f.step(Pose2{}, nullptr, &miss, 1, 0.33f).mode, Mode::TRACKING);  // count restarted
  miss.lost_duration = 0.66f;
  EXPECT_EQ(f.step(Pose2{}, nullptr, &miss, 1, 0.33f).mode, Mode::SEARCH);
}

TEST(StateMachine, NoFramesForTsilentTriggersSearch) {
  SearchFilter f;
  ASSERT_TRUE(f.init(test_params()));
  Observation hit = seen_at(1.5f, 0, 1.0f, 0);
  f.step(Pose2{}, nullptr, &hit, 1, 0.1f);
  SearchOutput out;
  int ticks = 0;
  do {
    out = f.step(Pose2{}, nullptr, nullptr, 0, 0.1f);
    ++ticks;
  } while (out.mode == Mode::TRACKING && ticks < 50);
  EXPECT_EQ(out.mode, Mode::SEARCH);
  EXPECT_EQ(out.lost, LossCause::kSilent);
  EXPECT_NEAR(out.lost_after, test_params().t_silent, 0.051f);
}

TEST(StateMachine, GiveUpAfterTmaxThenGoToLastSeenAndRotate) {
  Params p = test_params();
  p.t_max = 2.0f;
  SearchFilter f;
  ASSERT_TRUE(f.init(p));
  Observation hit = seen_at(2.0f, 1.0f, 0.5f, 0);
  f.step(Pose2{}, nullptr, &hit, 1, 0.1f);
  SearchOutput out;
  int ticks = 0;
  do {
    out = f.step(Pose2{}, nullptr, nullptr, 0, 0.1f);
  } while (out.mode != Mode::GIVE_UP && ++ticks < 100);
  ASSERT_EQ(out.mode, Mode::GIVE_UP);
  EXPECT_NEAR(out.time_since_loss, 2.0f, 0.15f);
  ASSERT_TRUE(out.path_valid);
  const Pose2& end = out.path.poses[out.path.size - 1];
  EXPECT_NEAR(end.x, 2.0f, 1e-3);  // the last-seen point, kept in odom
  EXPECT_NEAR(end.y, 1.0f, 1e-3);
  // At the last-seen point: a single pose that turns in place.
  out = f.step(Pose2{2.0f, 1.0f, 0.3f}, nullptr, nullptr, 0, 0.1f);
  ASSERT_EQ(out.path.size, 1);
  EXPECT_FLOAT_EQ(out.path.poses[0].x, 2.0f);
  EXPECT_GT(out.path.poses[0].yaw, 0.3f + 0.5f);
  // A late detection still recovers.
  EXPECT_EQ(f.step(Pose2{2.0f, 1.0f, 0.3f}, nullptr, &hit, 1, 0.1f).mode, Mode::TRACKING);
}

TEST(StateMachine, GiveUpWhenMassLeavesTheWindow) {
  SearchFilter f;
  ASSERT_TRUE(f.init(test_params()));
  Observation hit = seen_at(3.5f, 0, 2.0f, 0);  // fast, close to the window edge
  f.step(Pose2{}, nullptr, &hit, 1, 0.1f);
  SearchOutput out;
  int ticks = 0;
  do {
    out = f.step(Pose2{}, nullptr, nullptr, 0, 0.1f);
  } while (out.mode == Mode::TRACKING || (out.mode == Mode::SEARCH && ++ticks < 200));
  EXPECT_EQ(out.mode, Mode::GIVE_UP);
  EXPECT_GT(out.out_of_window, 0.5f);
  EXPECT_LT(out.time_since_loss, test_params().t_max);
}

TEST(StateMachine, ResetReturnsToTrackingWithoutTrack) {
  SearchFilter f;
  ASSERT_TRUE(f.init(test_params()));
  f.on_loss(track_at(1, 0, 1, 0), Pose2{}, nullptr);
  EXPECT_EQ(f.mode(), Mode::SEARCH);
  f.reset();
  EXPECT_EQ(f.mode(), Mode::TRACKING);
  EXPECT_EQ(f.step(Pose2{}, nullptr, nullptr, 0, 1.0f).mode, Mode::TRACKING);
}

}  // namespace
}  // namespace test
}  // namespace leader_search
