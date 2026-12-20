"""Scores one 2D-sim run from the ground truth: collisions, path length, distance to the leader, leader visibility,
how often the robot -> leader view is blocked (walls, movers, other people), clearance to walls and movers and to
other people (robot centre to their 0.25 m outline),
and how many published free regions hold a static outline point the lidar could see (within +-100 deg of the heading
and 3 m) deeper than TOL. Usage: monitor.py WORLD SECONDS OUT.json (also writes OUT-trace.json)."""
import json, math, sys, time
import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseArray, PoseStamped
from std_msgs.msg import UInt32
from follow_anywhere_interfaces.msg import PerceptionLeader, PerceptionFreeRegion
from go2_sim2d.world import World
from go2_sim2d.geometry import Box, Circle
from go2_sim2d import geometry

world_name, duration, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
TOL = 0.10  # m: a region may reach this far into an outline (lines through cell corners, 0.1 m cells, noise)

def outline(shape, step=0.05):
    c = shape.corners() if isinstance(shape, Box) else shape.corners(48)
    pts = []
    for a, b in zip(c, np.roll(c, -1, axis=0)):
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        pts += [a + (b - a) * i / n for i in range(n)]
    return np.array(pts)

def shoelace(points):
    # Area of a polygon given as geometry_msgs/Point (the region is clipped to the lidar window).
    xy = [(p.x, p.y) for p in points]
    return 0.5 * abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(xy, xy[1:] + xy[:1]))) if len(xy) > 2 else 0.0


class Monitor(Node):
    def __init__(self):
        super().__init__('run_monitor')
        w = World(world_name)
        self.world = w; self.movers = []; self.people = []
        self.los_samples = 0; self.los_blocked = 0; self.clearance = []; self.leader_inside = 0; self.people_clearance = []
        self.static_pts = np.vstack([outline(s) for s in w.static_shapes]) if w.static_shapes else np.zeros((0, 2))
        self.robot = None; self.leader = None; self.collisions = 0
        self.dist = []; self.vis = 0; self.leader_msgs = 0
        self.regions = 0; self.bad_regions = 0; self.worst = 0.0; self.lines = []; self.areas = []; self.rect_areas = []
        self.path = 0.0; self.t0 = time.time(); self.trace = []
        self.create_subscription(Odometry, '/sim/odometry', self.odom, 10)
        self.create_subscription(PoseStamped, '/sim/leader/pose', self.lead, 10)
        self.create_subscription(UInt32, '/sim/collisions', self.coll, 10)
        self.create_subscription(PerceptionLeader, '/perception/leader', self.pl, 10)
        self.create_subscription(PerceptionFreeRegion, '/perception/free_region', self.reg, 10)
        self.create_subscription(PoseArray, '/sim/movers', self.mov, 10)
        self.create_subscription(PoseArray, '/sim/people', self.ppl, 10)
        self.create_timer(0.1, self.sample)
    def odom(self, m):
        p = (m.pose.pose.position.x, m.pose.pose.position.y)
        if self.robot: self.path += math.dist(p, self.robot)
        self.robot = p
    def lead(self, m): self.leader = (m.pose.position.x, m.pose.position.y)
    def mov(self, m):
        self.movers = [(p.position.x, p.position.y, 2 * math.atan2(p.orientation.z, p.orientation.w)) for p in m.poses]
    def ppl(self, m): self.people = [(p.position.x, p.position.y) for p in m.poses]
    def coll(self, m): self.collisions = m.data
    def pl(self, m): self.leader_msgs += 1; self.vis += m.status == 1
    def sample(self):
        if not (self.robot and self.leader): return
        self.dist.append(math.dist(self.robot, self.leader))
        w = self.world
        solid = w.static_shapes + (w.mover_shapes(self.movers) if len(self.movers) == len(w.movers) else [])
        self.clearance.append(min((geometry.distance(sh, *self.robot) for sh in solid), default=math.inf))
        people = [math.dist(self.robot, (x, y)) - 0.25 for i, (x, y) in enumerate(self.people) if i != w.leader_index]
        if people: self.people_clearance.append(min(people))
        if time.time() - self.t0 > 17.0:   # the leader walks from 15 s
            others = [Circle(x, y, 0.25) for i, (x, y) in enumerate(self.people) if i != w.leader_index]
            self.los_samples += 1
            self.los_blocked += not geometry.line_of_sight(*self.robot, *self.leader, solid + others)
    def reg(self, m):
        if not m.valid: return
        self.regions += 1; self.lines.append(len(m.half_planes)); self.leader_inside += m.leader_inside
        self.areas.append(shoelace(m.polygon)); self.rect_areas.append(shoelace(m.rectangle))
        c, s = math.cos(m.odom_yaw), math.sin(m.odom_yaw)
        rel = self.static_pts - (m.odom_x, m.odom_y)
        ahead = np.abs((np.arctan2(rel[:, 1], rel[:, 0]) - m.odom_yaw + math.pi) % (2 * math.pi) - math.pi) < math.radians(100)
        near = self.static_pts[(np.hypot(rel[:, 0], rel[:, 1]) < 3.0) & ahead]   # where the L1 sees
        self.trace.append(dict(t=round(time.time() - self.t0, 2), pose=[m.odom_x, m.odom_y, m.odom_yaw], leader=self.leader,
            lines=[[hp.normal.x, hp.normal.y, hp.offset] for hp in m.half_planes],
            rect=[[p.x, p.y] for p in m.rectangle], poly=[[p.x, p.y] for p in m.polygon],
            ell=[m.ellipse_center.x, m.ellipse_center.y] + list(m.ellipse_shape), it=m.iterations))
        if len(near) == 0: return
        h = np.full(len(near), np.inf)
        for hp in m.half_planes:   # base_link line -> world
            nx, ny = c * hp.normal.x - s * hp.normal.y, s * hp.normal.x + c * hp.normal.y
            off = hp.offset + nx * m.odom_x + ny * m.odom_y
            h = np.minimum(h, nx * near[:, 0] + ny * near[:, 1] - off)
        depth = float(h.max())   # > 0: point inside the region by this much
        self.worst = max(self.worst, depth)
        self.bad_regions += depth > TOL

rclpy.init(); n = Monitor()
end = time.time() + duration
while time.time() < end: rclpy.spin_once(n, timeout_sec=0.1)
d = np.array(n.dist) if n.dist else np.array([np.nan])
moving = d[int(len(d) * 0.15):]  # leader starts walking at 15 s
r = dict(world=world_name, collisions=n.collisions, path_m=round(n.path, 1),
         leader_dist_mean=round(float(np.nanmean(moving)), 2), leader_dist_max=round(float(np.nanmax(d)), 2),
         leader_dist_final=round(float(d[-1]), 2), leader_visible=round(n.vis / max(1, n.leader_msgs), 2),
         regions=n.regions, regions_with_wall_inside=n.bad_regions, worst_depth_m=round(n.worst, 3),
         lines_mean=round(float(np.mean(n.lines)), 1) if n.lines else None, lines_max=max(n.lines) if n.lines else None,
         region_area_mean=round(float(np.mean(n.areas)), 2) if n.areas else None,
         view_blocked=round(n.los_blocked / max(1, n.los_samples), 3),
         clearance_min=round(float(np.min(n.clearance)), 2) if n.clearance else None,
         clearance_p05=round(float(np.percentile(n.clearance, 5)), 2) if n.clearance else None,
         people_clearance_min=round(float(np.min(n.people_clearance)), 2) if n.people_clearance else None,
         people_clearance_p05=round(float(np.percentile(n.people_clearance, 5)), 2) if n.people_clearance else None,
         people_time_within_0_5=round(float(np.mean(np.array(n.people_clearance) < 0.5)), 3) if n.people_clearance else None,
         region_leader_inside=round(n.leader_inside / max(1, n.regions), 2),
         rectangle_area_mean=round(float(np.mean(n.rect_areas)), 2) if n.rect_areas else None)
json.dump(r, open(out, 'w')); json.dump(n.trace, open(out.replace('.json', '-trace.json'), 'w')); print(json.dumps(r))
