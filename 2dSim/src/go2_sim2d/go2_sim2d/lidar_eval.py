"""Scores lidar_graph on the fake cloud against the ground truth (lidar_sim.launch.py running).

  ros2 run go2_sim2d lidar_eval --world office --duration 25 --out result.json

Two distances per published obstacle, both to the object whose outline is nearest the point:
  position error    2D distance from the published closest_point to the true closest point: the
                    point of the object nearest the robot. This is the accuracy of the output.
                    Walls, and objects standing against one, are published in pieces (lidar_graph
                    wallChunk, one per odom cell): there the nearest point within the piece's
                    cell counts too.
  surface distance  distance from the point to the outline, whatever the place along it. Only the
                    error ACROSS the surface: a point that slid along a wall still scores ~0. It
                    can be far below the grid's cell size, because a cell stores the mean position
                    of its points, and it must not be quoted as the position error.
Obstacles more than GHOST_DISTANCE from every outline belong to no object: counted as ghosts, left
out of the position error. Truth is taken at the message's stamp (the cloud's time).
"""

import argparse
import collections
import json
import math

import numpy as np

from go2_sim2d.geometry import Circle, distance, nearest_point

GHOST_DISTANCE = 0.3   # m
SMALL_RADIUS = 0.6     # m, lidar_graph wallExitRadius: nothing smaller is cut into pieces by itself
WALL_CHUNK = 0.5       # m, lidar_graph wallChunk
LINK_GAP = 0.3         # m, lidar_graph joins objects up to this close (maxReach 3 cells of 0.1 m)


def surface_distance(shape, x, y):
    """Distance to the shape's outline, from inside or outside."""
    if isinstance(shape, Circle):
        return abs(distance(shape, x, y))
    lx, ly = shape._local(x, y)
    inside = min(shape.sx / 2 - abs(lx), shape.sy / 2 - abs(ly))
    return inside if inside >= 0.0 else distance(shape, x, y)


def closest_in_cell(shape, robot_xy, x, y, cell=WALL_CHUNK):
    """Point of the shape's outline nearest the robot, within the odom cell that holds (x, y).

    None when the outline does not pass through the cell."""
    x0, y0 = math.floor(x / cell) * cell, math.floor(y / cell) * cell
    corners = shape.corners(180) if isinstance(shape, Circle) else shape.corners()
    best, best_d = None, math.inf
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        e = b - a
        lo, hi = 0.0, 1.0                               # part of the edge inside the cell
        for k, low in ((0, x0), (1, y0)):
            if abs(e[k]) < 1e-12:
                if not low <= a[k] <= low + cell:
                    lo, hi = 1.0, 0.0
                continue
            t = sorted(((low - a[k]) / e[k], (low + cell - a[k]) / e[k]))
            lo, hi = max(lo, t[0]), min(hi, t[1])
        if lo > hi:
            continue
        t = min(max(float((np.asarray(robot_xy) - a) @ e / (e @ e)), lo), hi)
        p = a + t * e
        d = math.hypot(p[0] - robot_xy[0], p[1] - robot_xy[1])
        if d < best_d:
            best, best_d = (float(p[0]), float(p[1])), d
    return best


def in_pieces(shapes):
    """Per shape: may lidar_graph publish it in pieces? Large shapes, and those linked to one."""
    large = [not isinstance(s, Circle) and s.radius > SMALL_RADIUS for s in shapes]
    walls = [s for s, big in zip(shapes, large) if big]
    return [big or any(distance(w, *c) < LINK_GAP for w in walls for c in s.corners())
            for s, big in zip(shapes, large)]


def score_point(x, y, robot_xy, shapes, pieces):
    """(surface distance, position error or None for a ghost, in pieces?) of one obstacle, odom.

    pieces: in_pieces(shapes)."""
    surface = [surface_distance(s, x, y) for s in shapes]
    i = int(np.argmin(surface))
    if surface[i] > GHOST_DISTANCE:
        return surface[i], None, False
    shape = shapes[i]
    tx, ty = nearest_point(shape, *robot_xy)
    error = math.hypot(x - tx, y - ty)
    if pieces[i]:
        piece = closest_in_cell(shape, robot_xy, x, y)
        if piece is not None:
            error = min(error, math.hypot(x - piece[0], y - piece[1]))
    return surface[i], error, pieces[i]


def stats(values):
    """Median, 95th percentile (m) and count."""
    if not len(values):
        return {'median': None, 'p95': None, 'n': 0}
    return {'median': float(np.median(values)), 'p95': float(np.percentile(values, 95)),
            'n': len(values)}


def main():
    import rclpy
    from follow_anywhere_interfaces.msg import PerceptionLeader, PerceptionObstacleArray
    from geometry_msgs.msg import PoseArray
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import PointCloud2

    from go2_sim2d.common import stamp_seconds, yaw_of
    from go2_sim2d.world import World

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--world', default='office')
    ap.add_argument('--duration', type=float, default=25.0)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    rclpy.init()
    node = rclpy.create_node('lidar_eval')
    world = World(args.world)
    truth = {k: collections.deque(maxlen=200) for k in ('robot', 'people', 'movers')}
    messages = {'cloud': [], 'obstacles': [], 'leader': []}
    result = collections.defaultdict(list)
    status = collections.Counter()

    def poses(msg):
        return [(p.position.x, p.position.y, yaw_of(p)) for p in msg.poses]

    def at(name, stamp):
        return min(truth[name], key=lambda item: abs(item[0] - stamp))[1]

    def to_odom(robot, p):
        c, s = math.cos(robot[2]), math.sin(robot[2])
        return robot[0] + c * p.x - s * p.y, robot[1] + s * p.x + c * p.y

    def ready():
        return all(truth.values())

    def on_obstacles(msg):
        if not ready():
            return
        t = stamp_seconds(msg.header)
        robot = at('robot', t)
        shapes = (world.static_shapes + world.mover_shapes(at('movers', t))
                  + world.people_shapes(at('people', t)))
        pieces = in_pieces(shapes)
        messages['obstacles'].append(len(msg.obstacles))
        for o in msg.obstacles:
            surface, error, piece = score_point(*to_odom(robot, o.closest_point), robot[:2],
                                                shapes, pieces)
            result['surface'].append(surface)
            if error is None:
                result['ghost'].append(surface)
            else:
                result['position'].append(error)
                result['position_pieces' if piece else 'position_single'].append(error)

    def on_leader(msg):
        if not ready():
            return
        status[msg.status] += 1
        if msg.status != PerceptionLeader.VISIBLE or world.leader_index is None \
                or not math.isfinite(msg.closest_point.x):
            return
        t = stamp_seconds(msg.header)
        robot = at('robot', t)
        person = world.people_shapes(at('people', t))[world.leader_index]
        x, y = to_odom(robot, msg.closest_point)
        tx, ty = nearest_point(person, *robot[:2])
        result['leader_position'].append(math.hypot(x - tx, y - ty))
        result['leader_surface'].append(surface_distance(person, x, y))

    def keep(name, value):
        return lambda m: truth[name].append((stamp_seconds(m.header), value(m)))

    node.create_subscription(Odometry, '/sim/odometry', keep('robot', lambda m: (
        m.pose.pose.position.x, m.pose.pose.position.y, yaw_of(m.pose.pose))), 10)
    node.create_subscription(PoseArray, '/sim/people', keep('people', poses), 10)
    node.create_subscription(PoseArray, '/sim/movers', keep('movers', poses), 10)
    node.create_subscription(PointCloud2, '/utlidar/cloud_base',
                             lambda m: messages['cloud'].append(m.width), qos_profile_sensor_data)
    node.create_subscription(PerceptionObstacleArray, '/perception/obstacles_combined',
                             on_obstacles, 10)
    node.create_subscription(PerceptionLeader, '/perception/leader', on_leader, 10)

    def now():
        return node.get_clock().now().nanoseconds * 1e-9

    wait_until = now() + 30.0
    while not (messages['obstacles'] and messages['cloud']):
        rclpy.spin_once(node, timeout_sec=0.1)
        if now() > wait_until:
            raise SystemExit('lidar_eval: no obstacles or cloud within 30 s')
    for values in (*messages.values(), *result.values(), status):
        values.clear()
    start = now()
    while now() - start < args.duration:
        rclpy.spin_once(node, timeout_sec=0.02)
    elapsed = now() - start

    counts = messages['obstacles']
    if not counts or not messages['cloud']:
        raise SystemExit('lidar_eval: the output stopped during the run')
    summary = {
        'world': args.world, 'duration': elapsed,
        'cloud_hz': len(messages['cloud']) / elapsed,
        'cloud_points': float(np.mean(messages['cloud'])),
        'output_hz': len(counts) / elapsed,
        'obstacles_median': float(np.median(counts)),
        'obstacles_min': min(counts), 'obstacles_max': max(counts),
        'ghost_percent': 100.0 * len(result['ghost']) / max(1, len(result['surface'])),
        'leader_visible_percent': 100.0 * status[PerceptionLeader.VISIBLE]
        / max(1, sum(status.values())),
        **{k: stats(result[k]) for k in ('position', 'position_pieces', 'position_single',
                                         'surface', 'leader_position', 'leader_surface')},
    }
    text = json.dumps(summary, indent=1)
    print(text)
    if args.out:
        with open(args.out, 'w') as f:
            f.write(text + '\n')
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
