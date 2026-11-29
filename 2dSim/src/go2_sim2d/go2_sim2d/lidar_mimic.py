"""What the robot's lidar_obstacles node publishes, mimicked from the sim's ground truth.

On the robot, navigation does not get one clean obstacle per object: it gets lidar_obstacles'
output (follow_anywhere_ws/src/lidar_obstacles), made from ~280 obstacle points per L1 cloud.
Measured in RosBag/2026-11-20 (sherch_1120_0945, Position_nav_lidar_test_1120_0909):
  - obstacles only within 6 m (obstacleMaxRange), and only within about +-110 deg of the
    front: behind the robot the upside-down, forward-pitched L1 sees floor, no obstacle points
  - walls come as rows of pieces about 0.5 m apart, not as one obstacle
  - 16-29 obstacles per message, 15 Hz; position_uncertainty 0.10, velocity_uncertainty 100
    (unknown) and line_of_sight_point NaN for the lidar-only pieces; the camera's people are
    fused in with the lidar's nearest point
This module follows the same pipeline, with the same parameter names and values as
lidar_obstacles_params.yaml, in 2D:
  1. cloud: `rays` random bearings in the lidar's obstacle field, cast to the first shape
     within range_max, with L1 range / bearing noise; hits as odom points
  2. hit grid: a cell (hit_cell_size, in odom) counts once min_cell_hits different clouds hit
     it within memory_seconds (single returns never do)
  3. clusters: points closer than max(link_distance, range * link_angle) are one cluster;
     too few points (min_cluster_points, falling to min_cluster_points_far at range_max) are
     dropped; clusters wider than max_cluster_radius are cut into chunk_size pieces on an odom
     grid, each its own obstacle
  4. fusion: each camera person (and the VISIBLE leader) takes the cluster nearest its point
     within the match gate: its closest point becomes the lidar's nearest point, and that
     cluster is not reported again. Every other cluster is a lidar-only obstacle.
  5. scan: 360 deg ranges from the clusters (bearing span interpolated), as the robot's
     /perception/scan, which is built from the obstacles too.
No ROS in here (fake_perception.py is the node).
"""

import math
from dataclasses import dataclass

import numpy as np

from go2_sim2d.geometry import ray_cast, wrap


@dataclass
class LidarMimicParams:
    # --- cloud (measured from the bags) -----------------------------------------------------
    rays: int = 420                 # bearings per cloud in the field (~280 obstacle hits indoors)
    fov_deg: float = 220.0          # obstacle points only within +-110 deg of the front
    range_min: float = 0.35         # rangeMin
    range_max: float = 6.0          # obstacleMaxRange
    range_std: tuple = (0.02, 0.005)  # L1: a + b * range
    bearing_std_deg: float = 0.3
    # --- hit grid (lidar_obstacles_params.yaml) ---------------------------------------------
    hit_cell_size: float = 0.1
    memory_seconds: float = 0.4
    min_cell_hits: int = 2
    max_points_per_cell: int = 8
    # --- clusters ---------------------------------------------------------------------------
    link_distance: float = 0.15
    link_angle: float = 0.04
    min_cluster_points: int = 3
    min_cluster_points_far: int = 2
    max_cluster_radius: float = 0.6
    chunk_size: float = 0.5         # wallChunk
    # --- fusion / output (bag values) -------------------------------------------------------
    match_gate: float = 0.5
    match_sigmas: float = 3.0
    static_position_sigma: float = 0.10   # bag: 0.10 on every lidar-only obstacle
    static_velocity_sigma: float = 100.0  # bag: 100 (velocity unknown)
    leader_hold_time: float = 1.0   # s the LOST leader's cluster is still not an obstacle
    scan_rays: int = 720


@dataclass
class Cluster:
    points: np.ndarray       # (n, 2) base_link
    closest: tuple           # nearest point to base_link
    centroid: tuple
    radius: float
    used: bool = False       # taken by a camera person / the leader


class LidarMimic:

    def __init__(self, params=None, seed=None, noise_scale=1.0):
        self.p = params or LidarMimicParams()
        self.noise_scale = noise_scale
        self.rng = np.random.default_rng(seed)
        self._cells = {}          # (ix, iy) -> {'hits': [t, ...], 'points': [(x, y), ...]}
        self._last_t = None
        self.clusters = []        # of the last cloud, base_link

    # ---- 1 + 2: cloud into the hit grid -------------------------------------------------------

    def add_cloud(self, robot, shapes, t):
        """One L1 cloud from robot pose (x, y, yaw) in odom at time t (s)."""
        p = self.p
        if self._last_t is not None and t < self._last_t:
            self._cells.clear()  # time went back (sim restart)
        self._last_t = t
        rx, ry, ryaw = robot
        half = math.radians(p.fov_deg) / 2
        bearings = self.rng.uniform(-half, half, p.rays)
        ranges, _ = ray_cast(rx, ry, bearings + ryaw, shapes, p.range_max)
        hit = np.isfinite(ranges) & (ranges >= p.range_min)
        r, b = ranges[hit], bearings[hit]
        if self.noise_scale > 0:
            r = r + self.rng.normal(0.0, 1.0, r.size) * (p.range_std[0] + p.range_std[1] * r) \
                * self.noise_scale
            b = b + self.rng.normal(0.0, math.radians(p.bearing_std_deg) * self.noise_scale, b.size)
        a = b + ryaw
        xs, ys = rx + r * np.cos(a), ry + r * np.sin(a)
        size = p.hit_cell_size
        for x, y in zip(xs.tolist(), ys.tolist()):
            key = (math.floor(x / size), math.floor(y / size))
            cell = self._cells.setdefault(key, {'hits': [], 'points': []})
            if not cell['hits'] or cell['hits'][-1] != t:
                cell['hits'].append(t)
            cell['points'].append((x, y))
            if len(cell['points']) > p.max_points_per_cell:
                del cell['points'][0]
        # Forget what is older than the memory.
        old = t - p.memory_seconds
        for key in [k for k, c in self._cells.items() if c['hits'][-1] < old]:
            del self._cells[key]
        for c in self._cells.values():
            while c['hits'] and c['hits'][0] < old:
                c['hits'].pop(0)

    def occupied_points(self):
        """Odom points of the cells hit by at least min_cell_hits clouds within the memory."""
        pts = [pt for c in self._cells.values() if len(c['hits']) >= self.p.min_cell_hits
               for pt in c['points']]
        return np.array(pts, dtype=float).reshape(-1, 2)

    # ---- 3: clusters --------------------------------------------------------------------------

    def cluster(self, robot):
        """Clusters of the occupied points, in base_link of robot (x, y, yaw) in odom."""
        p = self.p
        pts = self.occupied_points()
        rx, ry, ryaw = robot
        self.clusters = []
        if len(pts) == 0:
            return self.clusters
        n = len(pts)
        rng_odom = np.hypot(pts[:, 0] - rx, pts[:, 1] - ry)
        link = np.maximum(p.link_distance, rng_odom * p.link_angle)
        # Union-find over a hash grid of the link distance.
        parent = list(range(n))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        cell = max(p.link_distance, 1e-3)
        grid = {}
        keys = np.floor(pts / cell).astype(int)
        for i, (kx, ky) in enumerate(keys.tolist()):
            grid.setdefault((kx, ky), []).append(i)
        for i in range(n):
            reach = int(math.ceil(link[i] / cell))
            kx, ky = keys[i]
            for dx in range(-reach, reach + 1):
                for dy in range(-reach, reach + 1):
                    for j in grid.get((kx + dx, ky + dy), ()):
                        if j > i and math.hypot(pts[i, 0] - pts[j, 0], pts[i, 1] - pts[j, 1]) <= link[i]:
                            parent[root(i)] = root(j)
        groups = {}
        for i in range(n):
            groups.setdefault(root(i), []).append(i)
        c, s = math.cos(ryaw), math.sin(ryaw)

        def make(idx):
            q = pts[idx]
            bx = c * (q[:, 0] - rx) + s * (q[:, 1] - ry)
            by = -s * (q[:, 0] - rx) + c * (q[:, 1] - ry)
            base = np.column_stack((bx, by))
            k = int(np.argmin(np.hypot(bx, by)))
            cx, cy = float(bx.mean()), float(by.mean())
            radius = float(np.max(np.hypot(bx - cx, by - cy)))
            return Cluster(base, (float(bx[k]), float(by[k])), (cx, cy), radius)

        for idx in groups.values():
            idx = np.array(idx)
            cl = make(idx)
            r = math.hypot(*cl.closest)
            frac = min(1.0, max(0.0, r / p.range_max))
            need = int(round(p.min_cluster_points + frac * (p.min_cluster_points_far - p.min_cluster_points)))
            if len(idx) < need:
                continue
            if cl.radius > p.max_cluster_radius:
                # A wall: pieces on an odom grid of chunk_size (each with at least 2 points).
                chunks = {}
                for i in idx.tolist():
                    chunks.setdefault((math.floor(pts[i, 0] / p.chunk_size),
                                       math.floor(pts[i, 1] / p.chunk_size)), []).append(i)
                for members in chunks.values():
                    if len(members) >= 2:
                        self.clusters.append(make(np.array(members)))
            else:
                self.clusters.append(cl)
        return self.clusters

    # ---- 4: fusion ------------------------------------------------------------------------------

    def nearest(self, point, sigma, free_only=False):
        """The cluster nearest base_link `point` (by its nearest lidar point) within the match
        gate max(match_gate, match_sigmas * sigma); None if there is none."""
        p = self.p
        if not (math.isfinite(point[0]) and math.isfinite(point[1])):
            return None
        gate = max(p.match_gate, p.match_sigmas * sigma) if math.isfinite(sigma) else p.match_gate
        best, best_d = None, gate
        for cl in self.clusters:
            if free_only and cl.used:
                continue
            d = float(np.min(np.hypot(cl.points[:, 0] - point[0], cl.points[:, 1] - point[1])))
            if d <= best_d:
                best, best_d = cl, d
        return best

    def take(self, point, sigma):
        """Like nearest() among the clusters nobody took yet; marks the one found as taken."""
        best = self.nearest(point, sigma, free_only=True)
        if best is not None:
            best.used = True
        return best

    def lidar_sigma(self, point):
        """Position std of a lidar point at the range of `point` (at least 0.05 m)."""
        a, b = self.p.range_std
        return max(0.05, a + b * math.hypot(*point))

    def free_clusters(self):
        return [cl for cl in self.clusters if not cl.used]

    # ---- 5: scan ----------------------------------------------------------------------------------

    def scan(self):
        """360 deg ranges around base_link from -pi (scan_rays rays), +inf where empty."""
        n = self.p.scan_rays
        ranges = np.full(n, math.inf)
        step = 2 * math.pi / n
        for cl in self.clusters:
            b = np.arctan2(cl.points[:, 1], cl.points[:, 0])
            r = np.hypot(cl.points[:, 0], cl.points[:, 1])
            order = np.argsort(b)
            b, r = b[order], r[order]
            rays = np.floor((b + math.pi) / step).astype(int) % n
            for i in range(len(b)):
                ranges[rays[i]] = min(ranges[rays[i]], r[i])
                if i + 1 < len(b) and b[i + 1] - b[i] < math.pi:  # the span between neighbours
                    j0, j1 = rays[i], rays[i + 1]
                    for j in range(j0 + 1, j1):
                        f = (j - j0) / (j1 - j0)
                        ranges[j] = min(ranges[j], r[i] + f * (r[i + 1] - r[i]))
        ranges[ranges < self.p.range_min] = math.inf
        return -math.pi + np.arange(n) * step, ranges


def line_of_sight_to(cl, end, start=(0.30, 0.0)):
    """The cluster point nearest the segment start -> end (camera -> leader), base_link."""
    sx, sy = start
    ex, ey = end
    vx, vy = ex - sx, ey - sy
    l2 = vx * vx + vy * vy
    px, py = cl.points[:, 0] - sx, cl.points[:, 1] - sy
    u = np.clip((px * vx + py * vy) / l2, 0.0, 1.0) if l2 > 0 else np.zeros(len(px))
    d = np.hypot(px - u * vx, py - u * vy)
    k = int(np.argmin(d))
    return float(cl.points[k, 0]), float(cl.points[k, 1])


__all__ = ['LidarMimic', 'LidarMimicParams', 'Cluster', 'line_of_sight_to', 'wrap']
