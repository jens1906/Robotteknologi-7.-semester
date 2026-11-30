"""Scores one run of the lost-leader search (leader_search) in a search_* scene.

Listens to the sim's ground truth and the search node's output, decides the spec's pass
criterion for the scene (follow_anywhere_ws/docs/leader_search_spec.md, "Sim scenarios"),
writes one JSON line to result_file and exits after duration seconds (or once decided).

  /sim/odometry      robot ground truth (world = odom frame)
  /sim/leader/pose   leader ground truth
  /sim/collisions    contacts so far
  /search/mode       0 TRACKING, 1 SEARCH, 2 GIVE_UP
  /search/markers    id 0 = search target
  /search/path       checked against the scene's static shapes (paths through walls)

Besides the pass criterion: mean robot speed while TRACKING and while searching, and the share
of search paths with a segment through a static object.
"""

import json
import math

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from std_msgs.msg import UInt8, UInt32
from visualization_msgs.msg import MarkerArray

from go2_sim2d.geometry import line_of_sight
from go2_sim2d.world import World

TRACKING, SEARCH, GIVE_UP = 0, 1, 2

# Per scene: run length (s after start) and the spec's pass criterion.
SCENARIOS = {
    'search_corridor': {'duration': 80.0, 'check': 'reacquired', 'need': 0.95},
    'search_side_door': {'duration': 60.0, 'check': 'door_before_pass', 'need': 0.70,
                         'door': (7.4, 8.6, 1.25), 'pass_x': 8.0},
    'search_t_junction': {'duration': 65.0, 'check': 'few_switches', 'need': 1.0,
                          'max_switches': 2},
    'search_corner_stop': {'duration': 60.0, 'check': 'reacquired', 'need': 0.80},
    'search_walk_out': {'duration': 60.0, 'check': 'gave_up', 'need': 1.0},
    # Hard scenes (not in the spec; 'need' is a provisional bar): the leader hides where the
    # obvious path does not see it, or is lost far ahead around several corners. Passed when
    # the leader was lost after 'after' s (the hide, not a loss at start-up) and the run ends
    # with the robot tracking it again.
    'search_offices': {'duration': 90.0, 'check': 'found_at_end', 'need': 0.7, 'after': 30.0},
    'search_offices_return': {'duration': 100.0, 'check': 'found_at_end', 'need': 0.7,
                              'after': 22.0},
    'search_s_bend_niche': {'duration': 95.0, 'check': 'found_at_end', 'need': 0.7,
                            'after': 22.0},
    'search_hide_seek': {'duration': 80.0, 'check': 'found_at_end', 'need': 0.7, 'after': 20.0},
}
HARD = ['search_offices', 'search_offices_return', 'search_s_bend_niche', 'search_hide_seek']
T_MAX = 20.0          # leader_search default t_max
GOAL_JUMP = 2.0       # [m] intercept jump counted as a branch switch
FLIP_BACK = 6.0       # [s] a switch back to the goal before within this long is a flip-back
NEAR_CROSS = 3.0      # [m] along the path: a wall crossing this close counts as 'near'
SWITCH_JUMP = 1.0     # target jump [m] between two marker messages counted as a switch (rho)


class SearchEval(Node):

    def __init__(self):
        super().__init__('search_eval')
        self.declare_parameter('world', 'search_corridor')
        self.declare_parameter('result_file', '')
        self.declare_parameter('seed', -1)
        self.world = self.get_parameter('world').value
        if self.world not in SCENARIOS:
            raise ValueError(f'search_eval: no scenario for world {self.world}')
        self.cfg = SCENARIOS[self.world]
        self.robot = None
        self.leader = None
        self.mode = TRACKING
        self.target = None
        self.t0 = self.now()
        self.r = {'world': self.world, 'seed': self.get_parameter('seed').value,
                  'losses': 0, 'reacquired': 0, 'switches': 0, 'gave_up': False,
                  'give_up_after': None, 'door_before_pass': None, 'collisions': 0, 'collisions_searching': 0,
                  'first_loss_t': None, 'max_search_s': 0.0, 'losses_after': 0,
                  'final_mode': TRACKING, 'speed_tracking': None, 'speed_searching': None,
                  'goal_switches': 0, 'flip_backs': 0,
                  'paths': 0, 'paths_through_walls': 0, 'paths_through_walls_near': 0,
                  'wall_cross_log': []}
        self.shapes = World(self.world).static_shapes
        self.travel = {TRACKING: [0.0, 0.0], SEARCH: [0.0, 0.0]}  # mode: [metres, seconds]
        self.last_robot = None  # (t, x, y)
        self.loss_t = None
        self.goal = None          # intercept (marker 1's end) the plan heads for
        self.goal_hist = []       # (t, goal) of the last switches
        self.create_subscription(Odometry, '/sim/odometry', self._robot_cb, 10)
        self.create_subscription(PoseStamped, '/sim/leader/pose', self._leader_cb, 10)
        self.create_subscription(UInt32, '/sim/collisions', self._collisions_cb, 10)
        self.create_subscription(UInt8, '/search/mode', self._mode_cb, 10)
        self.create_subscription(MarkerArray, '/search/markers', self._markers_cb, 10)
        self.create_subscription(Path, '/search/path', self._path_cb, 10)
        self.occ = None
        self.create_subscription(OccupancyGrid, '/search/occupancy',
                                 lambda m: setattr(self, 'occ', m), 1)
        self.create_timer(0.5, self._check_done)
        self.done = False

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _robot_cb(self, m):
        self.robot = (m.pose.pose.position.x, m.pose.pose.position.y)
        t = self.now()
        if self.last_robot is not None and self.mode in self.travel and \
                self.leader_started(t):
            t0, x0, y0 = self.last_robot
            acc = self.travel[self.mode]
            acc[0] += math.dist((x0, y0), self.robot)
            acc[1] += t - t0
        self.last_robot = (t, *self.robot)

    def leader_started(self, t):
        # Before the leader walks the robot stands still while TRACKING: not counted.
        return self.r['first_loss_t'] is not None or t - self.t0 > 16.0

    def occ_along(self, a, b):
        """The search's occupancy (100 / 0 / -1) of the cells along a -> b, as a string."""
        m = self.occ
        if m is None:
            return ''
        r, w = m.info.resolution, m.info.width
        ox, oy = m.info.origin.position.x, m.info.origin.position.y
        out, last = [], None
        for i in range(11):
            x, y = a[0] + (b[0] - a[0]) * i / 10, a[1] + (b[1] - a[1]) * i / 10
            cx, cy = int((x - ox) // r), int((y - oy) // r)
            if (cx, cy) == last or not (0 <= cx < w and 0 <= cy < m.info.height):
                continue
            last = (cx, cy)
            out.append({100: '#', 0: '.', -1: '?'}.get(m.data[cy * w + cx], '!'))
        return ''.join(out)

    def _path_cb(self, m):
        if self.mode != SEARCH or len(m.poses) < 2:
            return
        pts = [(p.pose.position.x, p.pose.position.y) for p in m.poses]
        pts = pts[::3] + ([pts[-1]] if (len(pts) - 1) % 3 else [])
        self.r['paths'] += 1
        arc = 0.0
        for a, b in zip(pts, pts[1:]):
            if not line_of_sight(a[0], a[1], b[0], b[1], self.shapes):
                self.r['paths_through_walls'] += 1
                if arc < NEAR_CROSS:  # within the robot's view: a wall it should know about
                    self.r['paths_through_walls_near'] += 1
                    if len(self.r['wall_cross_log']) < 40:
                        self.r['wall_cross_log'].append(
                            [round(self.now() - self.t0, 1), *[round(v, 2) for v in (*a, *b)],
                             round(arc, 2), self.occ_along(a, b),
                             [round(v, 2) for v in self.robot] if self.robot else None])
                break
            arc += math.dist(a, b)

    def _leader_cb(self, m):
        self.leader = (m.pose.position.x, m.pose.position.y)

    def _collisions_cb(self, m):
        new = int(m.data) - self.r['collisions']
        if new > 0 and self.mode != TRACKING:
            self.r['collisions_searching'] += new
        self.r['collisions'] = int(m.data)

    def _mode_cb(self, m):
        mode, t = int(m.data), self.now() - self.t0
        if mode == SEARCH and self.mode == TRACKING:
            self.r['losses'] += 1
            self.loss_t = t
            self.target = None
            self.goal = None
            self.goal_hist = []
            if self.r['first_loss_t'] is None:
                self.r['first_loss_t'] = round(t, 2)
            if t >= self.cfg.get('after', 0.0):
                self.r['losses_after'] += 1
        if mode == TRACKING and self.mode != TRACKING:
            self.r['reacquired'] += 1
            if self.loss_t is not None:
                self.r['max_search_s'] = round(max(self.r['max_search_s'], t - self.loss_t), 2)
        if mode == GIVE_UP and self.mode != GIVE_UP:
            self.r['gave_up'] = True
            if self.loss_t is not None:
                self.r['give_up_after'] = round(t - self.loss_t, 2)
        self.mode = mode

    def _markers_cb(self, m):
        if self.mode != SEARCH:
            return
        for marker in m.markers:
            # Each message starts with a DELETEALL marker (id 0, pose 0): not the target.
            if marker.action != marker.ADD or marker.ns != 'search':
                continue
            if marker.id == 1 and len(marker.points) == 2:
                self._goal(marker.points[1])
            if marker.id != 0:
                continue
            p = (marker.pose.position.x, marker.pose.position.y)
            if self.target is not None and math.dist(p, self.target) > SWITCH_JUMP:
                self.r['switches'] += 1
            self.target = p
            door = self.cfg.get('door')
            if door and self.r['door_before_pass'] is None and self.robot is not None:
                x0, x1, ymin = door
                if x0 - 0.5 <= p[0] <= x1 + 0.5 and p[1] >= ymin:
                    self.r['door_before_pass'] = self.robot[0] < self.cfg['pass_x']

    def _goal(self, pt):
        """Branch switches: the intercept jumps by more than GOAL_JUMP. A flip-back returns to
        within GOAL_JUMP / 2 of the goal before last within FLIP_BACK s (one way, then the other,
        then back)."""
        g, t = (pt.x, pt.y), self.now()
        if self.goal is not None and math.dist(g, self.goal) > GOAL_JUMP:
            self.r['goal_switches'] += 1
            if len(self.goal_hist) >= 1:
                t1, g1 = self.goal_hist[-1]
                if t - t1 < FLIP_BACK and math.dist(g, g1) < GOAL_JUMP / 2:
                    self.r['flip_backs'] += 1
            self.goal_hist = (self.goal_hist + [(t, self.goal)])[-4:]
        self.goal = g

    def passed(self):
        """True / False, or None when the leader was never lost (the scenario did not happen)."""
        c, r = self.cfg['check'], self.r
        if r['losses'] == 0:
            return None
        if c == 'reacquired':
            return r['losses'] > 0 and r['reacquired'] > 0
        if c == 'door_before_pass':
            return bool(r['door_before_pass'])
        if c == 'few_switches':
            return r['losses'] > 0 and r['switches'] <= self.cfg['max_switches']
        if c == 'found_at_end':
            if r['losses_after'] == 0:
                return None  # never lost after start-up: the scene did not happen
            return r['final_mode'] == TRACKING
        if c == 'gave_up':
            return r['gave_up'] and r['give_up_after'] is not None and \
                r['give_up_after'] <= T_MAX + 1.0
        return False

    def _check_done(self):
        if self.done or self.now() - self.t0 < self.cfg['duration']:
            return
        self.done = True
        self.r['final_mode'] = self.mode
        for mode, key in ((TRACKING, 'speed_tracking'), (SEARCH, 'speed_searching')):
            d, s = self.travel[mode]
            self.r[key] = round(d / s, 3) if s > 1.0 else None
        self.r['passed'] = self.passed()
        line = json.dumps(self.r)
        self.get_logger().info(f'result: {line}')
        path = self.get_parameter('result_file').value
        if path:
            with open(path, 'a') as f:
                f.write(line + '\n')
        raise SystemExit(0)


def main():
    rclpy.init()
    node = SearchEval()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
