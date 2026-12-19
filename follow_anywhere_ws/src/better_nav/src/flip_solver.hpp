#pragma once

// Double-buffered OSQP solver on its own thread. No ROS in here.
//
// There are two complete OSQP workspaces. The feeder thread loads the next QP
// into the back one (matrix copy and KKT refactorisation included) while the
// solver thread works on the front one. The solver thread only waits for the
// flag, calls osqp_solve() and sets the flag again.
//
//   IDLE --flip()--> SOLVE --solver thread--> DONE --collect()--> IDLE
//
// The flag also decides who owns the front workspace: the solver thread during
// SOLVE, the feeder otherwise. The back workspace always belongs to the feeder.
// All public functions must be called from the one feeder thread.

#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#include <osqp.h>

class FlipSolver {
public:
  FlipSolver() : worker([this]() { run(); }) {}

  ~FlipSolver() {
    {
      std::lock_guard<std::mutex> lock(mutex);
      quit = true;
    }
    wake.notify_one();
    worker.join(); // at most one solve (settings.time_limit)
    for (OSQPSolver *&s : slots)
      drop(s);
  }

  FlipSolver(const FlipSolver &) = delete;
  FlipSolver &operator=(const FlipSolver &) = delete;

  // Puts a QP in the back workspace, replacing one that was not flipped yet.
  // Never waits for the solver thread. The sparsity must be the same every time.
  bool load(OSQPCscMatrix &P, std::vector<OSQPFloat> &q, OSQPCscMatrix &A,
            std::vector<OSQPFloat> &l, std::vector<OSQPFloat> &u,
            const OSQPSettings &settings) {
    OSQPSolver *&s = slots[1 - front];
    OSQPInt err;
    if (s) {
      err = osqp_update_data_vec(s, q.data(), l.data(), u.data());
      if (!err)
        err = osqp_update_data_mat(s, P.x, nullptr, P.nzmax, A.x, nullptr,
                                   A.nzmax);
    } else {
      err = osqp_setup(&s, &P, q.data(), &A, l.data(), u.data(), A.m, A.n,
                       &settings);
    }
    if (err)
      drop(s); // set up from scratch next time
    loaded = err == 0;
    return loaded;
  }

  // Swaps the buffers and starts the solver thread on the loaded QP. False if
  // nothing is loaded, or the solver still runs or its answer was not collected.
  bool flip() {
    if (!loaded || flag() != IDLE)
      return false;
    front = 1 - front;
    loaded = false;
    // This workspace last ran two QPs ago; start it from the newest answer.
    if (!x.empty())
      osqp_warm_start(slots[front], x.data(), y.data());
    {
      std::lock_guard<std::mutex> lock(mutex);
      state = SOLVE;
    }
    wake.notify_one();
    return true;
  }

  // The finished solver with its answer, or nullptr if there is no new one.
  // Valid until the next load().
  const OSQPSolver *collect() {
    if (flag() != DONE)
      return nullptr;
    {
      std::lock_guard<std::mutex> lock(mutex);
      state = IDLE;
    }
    const OSQPSolver *s = slots[front];
    const OSQPInt status = s->info->status_val;
    if (status == OSQP_SOLVED || status == OSQP_SOLVED_INACCURATE) {
      OSQPInt m = 0, n = 0;
      osqp_get_dimensions(slots[front], &m, &n);
      x.assign(s->solution->x, s->solution->x + n);
      y.assign(s->solution->y, s->solution->y + m);
    }
    return s;
  }

  // A QP was flipped in and its answer has not been collected.
  bool busy() { return flag() != IDLE; }

private:
  enum State { IDLE, SOLVE, DONE };

  State flag() {
    std::lock_guard<std::mutex> lock(mutex);
    return state;
  }

  static void drop(OSQPSolver *&s) {
    if (s)
      osqp_cleanup(s);
    s = nullptr;
  }

  void run() {
    std::unique_lock<std::mutex> lock(mutex);
    while (true) {
      wake.wait(lock, [this]() { return quit || state == SOLVE; });
      if (quit)
        return;
      OSQPSolver *s = slots[front];
      lock.unlock();
      osqp_solve(s);
      lock.lock();
      state = DONE;
    }
  }

  OSQPSolver *slots[2] = {nullptr, nullptr};
  int front = 0;       // only changed by the feeder while IDLE
  bool loaded = false; // feeder only
  std::vector<OSQPFloat> x, y; // last good answer, feeder only

  std::mutex mutex; // guards state and quit, never held during a solve
  std::condition_variable wake;
  State state = IDLE;
  bool quit = false;
  std::thread worker; // last: starts when everything above exists
};
