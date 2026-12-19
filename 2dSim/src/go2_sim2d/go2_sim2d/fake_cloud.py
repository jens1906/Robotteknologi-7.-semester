"""Fake Unitree L1 cloud: /utlidar/cloud_base made from the 2D sim's ground truth.

The real lidar nodes (follow_anywhere_ws/src/lidar_graph, lidar_obstacles) read the robot's
3D cloud, not the sim's /perception/* output. This node gives them one, so they can be run
and tuned in the 2D worlds. Every number below is measured on the robot, from the bags
go2_all_topics_6_10_11_28 (/utlidar/cloud and /utlidar/cloud_base of the same scans),
2026-11-20/sherch_1120_0945 and Position_nav_lidar_test_1120_0909 (2dSim/tools/fit_lidar.py
measures them again and compares):

  - world: the 2D shapes extruded to their scene height (box size z, cylinder length, wall
    height; people PERSON_HEIGHT), on a flat floor; rays hit their sides and, for objects
    lower than the sensor, their tops
  - sensor: the L1 at mount_xyz / mount_rpy in base_link (go2_mounts.yaml, solved from the
    bag): upside down, its 90 deg dome pointing down. Its scan pattern as in /utlidar/cloud:
    a rotating mirror sweeps half circles through the dome axis, horizon to horizon, one
    point every scan_step_deg (0.58), each half circle line_step_deg (7.27) further round in
    azimuth than the last; ~14 lines = points (4169 +- 19; indoors every ray returns) per
    scan, and the sweep goes on where the last scan stopped (+102 deg per scan). So points
    are dense along the lines and near the dome axis (the floor under the sensor)
  - noise: the point is reported along a direction 0.37 deg (per axis) off the ray that hit,
    plus 2 mm range noise (fitted to the floor's spread: 0.5 cm at 0.7 m to 3.6 cm at 4 m;
    the L1's spec of 2 cm range noise is too much). The direction error drifts along the
    scan (AR(1), angle_correlation 0.8 per point; floor residuals in the bag: 0.79 to the
    next point, 0.37 five points on), so neighbours keep their spacing
  - body attitude: the floor in base_link is not level: on average it rises floor_pitch_deg
    ahead and floor_roll_deg to the left, plus attitude_std_deg per scan, at floor_z
  - Unitree's cloud_base filter, as found in the bag (cloud_base is an exact subset of
    cloud): everything with x < crop_x_max and |y| < crop_half_width (the floor under and
    behind the body, the body itself) is dropped, then in scan order every point closer than
    min_spacing to a point already kept. That leaves ~1400 of the ~4170 points: about 15 % at
    0.4 m from the sensor, 65 % at 1 m, all beyond 2 m. min_spacing 1.65 cm is fitted so
    that on the sim's scans the same share of object points is kept as in the bag at every
    range (0.6-2 m: 38/46/61/73 % vs 40/49/59/74 %); floor at 0.8-1.5 m is kept more often
    (93-98 % vs 73-77 %). On the bag's own /utlidar/cloud the rule keeps 1459 points / scan
    (cloud_base: 1399; 1.8 cm would give 1395) and decides 77 % of the points the same way

Subscribes (ground truth): /sim/odometry, /sim/people, /sim/movers
Publishes: /utlidar/cloud_base  sensor_msgs/PointCloud2  base_link, `rate` Hz, the robot's
           32-byte layout (x, y, z, intensity float32; ring uint16; time float32)
The stamp is the stamp of the /sim/odometry pose the cloud was made from, so a node that
looks the pose up in /utlidar/robot_odom (same clock, no drift) gets exactly that pose.

Not modelled: motion during the 68 ms scan (every ray is cast from one pose), reflectivity
(rays into the open return nothing, as on the robot; dark or shiny surfaces always return),
the floor kept slightly too often at 0.8-1.5 m (above), the Go2 clock offset (the robot
stamps ~40-55 s behind the PC; lidar_graph estimates it, here it is 0).
"""

import dataclasses
import math
from dataclasses import dataclass

import numpy as np

from go2_sim2d.geometry import Circle

FULL_DTYPE = np.dtype({
    'names': ['x', 'y', 'z', 'intensity', 'ring', 'time'],
    'formats': ['<f4', '<f4', '<f4', '<f4', '<u2', '<f4'],
    'offsets': [0, 4, 8, 16, 20, 24],
    'itemsize': 32,
})
FRAME_DURATION = 0.068  # s, the time field spans one scan, as on the robot


@dataclass
class CloudParams:
    points: int = 4169              # directions per scan (bag: 4169, std 19)
    points_std: float = 19.0
    range_max: float = 30.0         # m, L1 spec (90 % reflectivity)
    mount_xyz: tuple = (0.28216, 0.0, 0.0)              # utlidar_lidar in base_link
    mount_rpy: tuple = (-2.92072, -0.14132, -1.01053)   # (go2_mounts.yaml, from the bag)
    scan_step_deg: float = 0.58     # between points along a line (bag: 0.53-0.68)
    line_step_deg: float = 7.27     # azimuth from one half-circle line to the next
    range_std: float = 0.002        # m
    angle_std_deg: float = 0.37     # direction jitter per axis ...
    angle_correlation: float = 0.8  # ... correlated with the previous point's by this
    floor_z: float = -0.378         # floor height under base_link (bags: -0.373 .. -0.381)
    floor_pitch_deg: float = 1.7    # floor dz/dx in base_link (bags: +0.7 .. +2.5 deg)
    floor_roll_deg: float = 0.6     # floor dz/dy (bags: +0.1 .. +1.5 deg)
    attitude_std_deg: float = 1.0   # per scan and axis (bags: plane fits vary by 0.9-1.7 deg)
    crop_x_max: float = 0.31        # cloud_base drops x < this ...
    crop_half_width: float = 0.35   # ... with |y| < this, at any height
    min_spacing: float = 0.0165     # m, cloud_base drops points this close to a kept one


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = (math.cos(r), math.sin(r), math.cos(p), math.sin(p),
                              math.cos(y), math.sin(y))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def side_entries(ox, oy, angles, shapes):
    """(M, S) horizontal distance along each ray to where it enters each shape's footprint.

    inf where the ray misses the shape (or starts inside it)."""
    m = len(angles)
    out = np.full((m, len(shapes)), math.inf)
    if not shapes:
        return out
    d = np.column_stack((np.cos(angles), np.sin(angles)))
    for i, shape in enumerate(shapes):
        if isinstance(shape, Circle):
            f = np.array([ox - shape.cx, oy - shape.cy])
            b = d @ f
            c = f @ f - shape.r ** 2
            disc = b * b - c
            t = -b - np.sqrt(np.maximum(disc, 0.0))
            out[:, i] = np.where((disc >= 0.0) & (t > 0.0) & (c > 0.0), t, math.inf)
            continue
        corners = shape.corners()
        best = np.full(m, math.inf)
        for a, e in zip(corners, np.roll(corners, -1, axis=0) - corners):
            px, py = a[0] - ox, a[1] - oy
            denom = d[:, 0] * e[1] - d[:, 1] * e[0]
            with np.errstate(divide='ignore', invalid='ignore'):
                t = (px * e[1] - py * e[0]) / denom
                u = (d[:, 1] * px - d[:, 0] * py) / denom
            hit = (np.abs(denom) > 1e-12) & (t > 0.0) & (u >= 0.0) & (u <= 1.0)
            best = np.minimum(best, np.where(hit, t, math.inf))
        out[:, i] = best
    return out


def inside(shape, x, y):
    """True where (x, y) lies inside the shape's footprint."""
    if isinstance(shape, Circle):
        return (x - shape.cx) ** 2 + (y - shape.cy) ** 2 <= shape.r ** 2
    c, s = math.cos(shape.yaw), math.sin(shape.yaw)
    dx, dy = x - shape.cx, y - shape.cy
    return (np.abs(c * dx + s * dy) <= shape.sx / 2) & (np.abs(-s * dx + c * dy) <= shape.sy / 2)


def thin(points, spacing):
    """Indices of the points kept when, in order, each point closer than `spacing` to an
    already kept point is dropped (hash grid of `spacing` cells)."""
    if spacing <= 0 or len(points) == 0:
        return np.arange(len(points))
    keys = np.floor(points / spacing).astype(np.int64)
    s2 = spacing * spacing
    grid = {}
    kept = []
    pts = points.tolist()
    for i, (kx, ky, kz) in enumerate(keys.tolist()):
        x, y, z = pts[i]
        close = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for (qx, qy, qz) in grid.get((kx + dx, ky + dy, kz + dz), ()):
                        if (qx - x) ** 2 + (qy - y) ** 2 + (qz - z) ** 2 < s2:
                            close = True
                            break
                    if close:
                        break
                if close:
                    break
            if close:
                break
        if not close:
            grid.setdefault((kx, ky, kz), []).append((x, y, z))
            kept.append(i)
    return np.array(kept, dtype=int)


class FakeCloud:
    """L1 scans as cloud_base, in base_link, from the robot's true pose and the world. No ROS."""

    def __init__(self, params=None, seed=None, noise_scale=1.0):
        self.p = params or CloudParams()
        self.noise_scale = noise_scale
        self.rng = np.random.default_rng(seed)
        self.mount_rot = _rpy(*self.p.mount_rpy)
        self._sample = self.rng.uniform(0.0, 1e4)   # mirror position (samples), carried on

    def directions(self, n):
        """The next n unit directions of the L1's sweep, in the sensor frame (dome axis +z),
        in scan order. The mirror turns scan_step_deg per sample; only the lower half of each
        turn (a half circle through the axis) is inside the dome."""
        step = math.radians(self.p.scan_step_deg)
        per_turn = 2 * math.pi / step
        per_line = math.radians(self.p.line_step_deg)
        need = int(n * per_turn / (per_turn // 2) * 1.02) + int(per_turn) + 2
        k = self._sample + np.arange(need)
        phase = np.mod(k * step, 2 * math.pi)
        theta = phase - math.pi / 2                 # signed angle from the axis
        visible = np.flatnonzero(np.abs(theta) < math.pi / 2)[:n]
        k, theta = k[visible], theta[visible]
        self._sample = float(k[-1] + 1) if len(k) else self._sample + need
        alpha = (k / per_turn) * per_line            # azimuth of the line's plane
        s = np.sin(theta)
        return np.column_stack((s * np.cos(alpha), s * np.sin(alpha), np.cos(theta)))

    def _drift(self, n, sigma):
        """(n, 3) AR(1) noise along the scan: std sigma, angle_correlation from point to point."""
        a = min(max(self.p.angle_correlation, 0.0), 0.999)
        w = self.rng.normal(0.0, sigma * math.sqrt(1.0 - a * a), (n, 3))
        w[0] = self.rng.normal(0.0, sigma, 3) if not hasattr(self, '_last_drift') \
            else a * self._last_drift + w[0]
        for i in range(1, n):
            w[i] += a * w[i - 1]
        self._last_drift = w[-1].copy()
        return w

    def scan(self, robot, shapes, heights):
        """The full scan (/utlidar/cloud's points) in base_link, in scan order: (N, 3)."""
        p = self.p
        rx, ry, ryaw = robot
        n = max(1, int(round(p.points + (self.rng.normal(0.0, p.points_std) if self.noise_scale > 0
                                         else 0.0))))
        d = self.directions(n) @ self.mount_rot.T          # base_link, the rays cast
        reported = d                                        # ... and where they are reported
        if self.noise_scale > 0 and p.angle_std_deg > 0:
            reported = d + self._drift(len(d), math.radians(p.angle_std_deg) * self.noise_scale)
            reported /= np.linalg.norm(reported, axis=1)[:, None]
        # Body attitude: base_link -> a frame level with the floor (z up, the robot's yaw).
        # The floor seen in base_link then rises ~floor_pitch_deg ahead, ~floor_roll_deg left.
        jitter = math.radians(p.attitude_std_deg) * self.noise_scale
        pitch = math.radians(p.floor_pitch_deg) + (self.rng.normal(0.0, jitter) if jitter > 0 else 0.0)
        roll = math.radians(p.floor_roll_deg) + (self.rng.normal(0.0, jitter) if jitter > 0 else 0.0)
        rot = _rpy(-roll, pitch, 0.0)
        origin = rot @ np.asarray(p.mount_xyz, dtype=float)
        d = d @ rot.T
        reported = reported @ rot.T
        floor_z = p.floor_z

        # Distance along each ray (unit direction) to the floor ...
        with np.errstate(divide='ignore'):
            tau = np.where(d[:, 2] < 0.0, (floor_z - origin[2]) / d[:, 2], math.inf)
        if shapes:
            heights = np.asarray(heights, dtype=float)
            c, s = math.cos(ryaw), math.sin(ryaw)
            ox = rx + c * origin[0] - s * origin[1]
            oy = ry + s * origin[0] + c * origin[1]
            h = np.hypot(d[:, 0], d[:, 1])
            azimuth = np.arctan2(d[:, 1], d[:, 0]) + ryaw
            # ... to the side of each shape, where it hits within the shape's height ...
            with np.errstate(divide='ignore', invalid='ignore'):
                t_side = side_entries(ox, oy, azimuth, shapes) / h[:, None]
            z = origin[2] + d[:, 2:3] * t_side
            top = floor_z + heights[None, :]
            t_side = np.where((h[:, None] > 1e-9) & (z >= floor_z) & (z <= top), t_side, math.inf)
            tau = np.minimum(tau, t_side.min(axis=1))
            # ... and to the top of the objects lower than the sensor.
            down = d[:, 2] < 0.0
            dwx = np.cos(azimuth) * h
            dwy = np.sin(azimuth) * h
            for i, shape in enumerate(shapes):
                if floor_z + heights[i] >= origin[2]:
                    continue
                with np.errstate(divide='ignore', invalid='ignore'):
                    t_top = (floor_z + heights[i] - origin[2]) / d[:, 2]
                hit = down & inside(shape, ox + dwx * t_top, oy + dwy * t_top)
                tau = np.where(hit & (t_top < tau), t_top, tau)

        keep = np.isfinite(tau) & (tau <= p.range_max)
        tau, reported = tau[keep], reported[keep]
        if self.noise_scale > 0 and p.range_std > 0:
            tau = tau + self.rng.normal(0.0, p.range_std * self.noise_scale, tau.size)
        return (origin + tau[:, None] * reported) @ rot   # level -> base_link

    def cloud_base(self, points):
        """Unitree's cloud_base filter: the crop around the body, then the spacing filter."""
        p = self.p
        out = ~((points[:, 0] < p.crop_x_max) & (np.abs(points[:, 1]) < p.crop_half_width))
        points = points[out]
        return points[thin(points, p.min_spacing)]

    def generate(self, robot, shapes, heights):
        """/utlidar/cloud_base of robot (x, y, yaw) in odom: (N, 3) in base_link, scan order.

        shapes: 2D footprints in odom; heights: their heights above the floor."""
        return self.cloud_base(self.scan(robot, shapes, heights))

    def to_struct(self, points):
        """The points in the robot's 32-byte PointCloud2 layout (time follows scan order)."""
        n = len(points)
        out = np.zeros(n, dtype=FULL_DTYPE)
        out['x'], out['y'], out['z'] = points.T
        rng = np.linalg.norm(points - np.asarray(self.p.mount_xyz), axis=1)
        out['intensity'] = np.clip(255.0 - 25.0 * rng, 10.0, 255.0).round()
        out['ring'] = 1
        out['time'] = np.linspace(0.0, FRAME_DURATION, n, endpoint=False)
        return out


# ---- ROS node --------------------------------------------------------------------------------

def _make_node_class():
    from geometry_msgs.msg import PoseArray
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from sensor_msgs.msg import PointCloud2, PointField

    from go2_sim2d.common import ROBOT_QOS, yaw_of
    from go2_sim2d.world import PERSON_HEIGHT, World

    fields = [
        PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name='intensity', offset=16, datatype=PointField.FLOAT32, count=1),
        PointField(name='ring', offset=20, datatype=PointField.UINT16, count=1),
        PointField(name='time', offset=24, datatype=PointField.FLOAT32, count=1),
    ]

    class FakeCloudNode(Node):

        def __init__(self):
            super().__init__('fake_cloud')
            world = self.declare_parameter('world', 'open_field').value
            rate = self.declare_parameter('rate', 15.0).value
            seed = self.declare_parameter('seed', -1).value
            noise = self.declare_parameter('noise_scale', 1.0).value
            params = CloudParams()
            for f in dataclasses.fields(CloudParams):
                value = self.declare_parameter(f.name, getattr(params, f.name)).value
                setattr(params, f.name, tuple(value) if isinstance(value, (list, tuple)) else value)
            self.world = World(world)
            self.cloud = FakeCloud(params, seed if seed >= 0 else None, noise)
            self._odom = None
            self._people = []
            self._movers = []
            self.create_subscription(Odometry, '/sim/odometry', self._odom_cb, 10)
            self.create_subscription(PoseArray, '/sim/people', self._people_cb, 10)
            self.create_subscription(PoseArray, '/sim/movers', self._movers_cb, 10)
            self.pub = self.create_publisher(PointCloud2, '/utlidar/cloud_base', ROBOT_QOS)
            self.create_timer(1.0 / rate, self._publish)
            self.get_logger().info(
                f'fake_cloud started: /utlidar/cloud_base {rate:.0f} Hz, {params.points} rays, '
                f'cloud_base crop x<{params.crop_x_max} |y|<{params.crop_half_width}, spacing '
                f'{params.min_spacing} m, noise x{noise}')

        def _odom_cb(self, msg):
            self._odom = msg

        def _people_cb(self, msg):
            self._people = [(q.position.x, q.position.y, yaw_of(q)) for q in msg.poses]

        def _movers_cb(self, msg):
            self._movers = [(q.position.x, q.position.y, yaw_of(q)) for q in msg.poses]

        def _publish(self):
            if self._odom is None:
                return
            w = self.world
            shapes, heights = list(w.static_shapes), list(w.static_heights)
            if len(self._movers) == len(w.movers):
                shapes += w.mover_shapes(self._movers)
                heights += w.mover_heights
            shapes += w.people_shapes(self._people)
            heights += [PERSON_HEIGHT] * len(self._people)
            pose = self._odom.pose.pose
            robot = (pose.position.x, pose.position.y, yaw_of(pose))
            data = self.cloud.to_struct(self.cloud.generate(robot, shapes, heights))
            msg = PointCloud2()
            msg.header.stamp = self._odom.header.stamp
            msg.header.frame_id = 'base_link'
            msg.height = 1
            msg.width = len(data)
            msg.fields = fields
            msg.is_bigendian = False
            msg.point_step = FULL_DTYPE.itemsize
            msg.row_step = msg.point_step * msg.width
            msg.is_dense = True
            msg.data = data.tobytes()
            self.pub.publish(msg)

    return FakeCloudNode


def main():
    from go2_sim2d.common import run
    run(_make_node_class())


if __name__ == '__main__':
    main()
