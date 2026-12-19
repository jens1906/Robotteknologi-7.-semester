"""Stands in for the perception stack: leader and obstacles made from the sim's ground truth.

Works only from the ground-truth topics and the scene file (for the static
objects and the movers' sizes), not from sim internals.

Subscribes (ground truth):
  /sim/odometry  (nav_msgs/Odometry)        the robot's true pose
  /sim/people    (geometry_msgs/PoseArray)  scene order; the leader is the one named "leader"
  /sim/movers    (geometry_msgs/PoseArray)  scene order
Publishes (what the real perception stack will publish):
  /perception/leader      (follow_anywhere_interfaces/PerceptionLeader)         base_link
  /perception/obstacles   (follow_anywhere_interfaces/PerceptionObstacleArray)  base_link
  /perception/scan        (sensor_msgs/LaserScan)  base_link, 360 deg

obstacle_model:
  lidar_obstacles (default)  what the robot's lidar_obstacles node publishes (lidar_mimic.py):
                             obstacles from a mimicked L1 cloud at `rate` Hz (walls as 0.5 m
                             pieces, 6 m, +-110 deg), the camera's people fused in, the leader
                             at `camera_rate` Hz, the scan built from the clusters
  ideal                      one exact obstacle per object in the sensor fields (the old model),
                             everything at `rate` Hz, the scan ray cast at `scan_rate` Hz
  camera                     only the camera part (perception_node): the leader and the people
                             the camera sees, at `camera_rate` Hz, no scan. For the real lidar
                             nodes fed by fake_cloud (launch/lidar_sim.launch.py)

Noise, sensor fields and the other parameters: perception.Params, lidar_mimic.LidarMimicParams
(as mimic_<name>) and config/perception.yaml.
"""

import dataclasses
import math

from follow_anywhere_interfaces.msg import (PerceptionLeader, PerceptionObstacle,
                                            PerceptionObstacleArray)
from geometry_msgs.msg import Point, PoseArray, Vector3
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import LaserScan

from go2_sim2d.common import run, stamp_seconds, yaw_of
from go2_sim2d.lidar_mimic import LidarMimic, LidarMimicParams, line_of_sight_to
from go2_sim2d.perception import (CLASS_LEADER, CLASS_PERSON, SENSOR_CAMERA, Entity,
                                  FakePerception, Leader, LeaderTracker, Obstacle, Params,
                                  VelocityTracker, LOST, VISIBLE)
from go2_sim2d.world import World


class FakePerceptionNode(Node):

    def __init__(self):
        super().__init__('fake_perception')
        self.declare_parameter('world', 'open_field')
        self.declare_parameter('rate', 15.0)
        self.declare_parameter('scan_rate', 15.0)
        self.declare_parameter('seed', -1)
        params = Params()
        for f in dataclasses.fields(Params):
            value = self.declare_parameter(f.name, getattr(params, f.name)).value
            setattr(params, f.name, list(value) if isinstance(value, (list, tuple)) else value)
        seed = self.get_parameter('seed').value
        self.model = self.declare_parameter('obstacle_model', 'lidar_obstacles').value
        if self.model not in ('lidar_obstacles', 'ideal', 'camera'):
            raise ValueError(f"obstacle_model must be lidar_obstacles, ideal or camera, "
                             f"not '{self.model}'")
        camera_rate = self.declare_parameter('camera_rate', 8.0).value
        mimic = LidarMimicParams()
        for f in dataclasses.fields(LidarMimicParams):
            value = self.declare_parameter('mimic_' + f.name, getattr(mimic, f.name)).value
            setattr(mimic, f.name, tuple(value) if isinstance(value, (list, tuple)) else value)

        self.world = World(self.get_parameter('world').value)
        self.perception = FakePerception(params, seed if seed >= 0 else None)
        self.mimic = LidarMimic(mimic, seed + 1 if seed >= 0 else None, params.noise_scale)
        self._camera = (Leader(), [])  # last camera frame: leader and camera people
        self.tracker = VelocityTracker()
        self.leader_tracker = LeaderTracker()
        self.leader_id = (self.world.person_id(self.world.leader_index)
                          if self.world.leader_index is not None else None)
        self._robot = None
        self._people = []
        self._movers = []

        self.create_subscription(Odometry, '/sim/odometry', self._odom_cb, 10)
        self.create_subscription(PoseArray, '/sim/people', self._people_cb, 10)
        self.create_subscription(PoseArray, '/sim/movers', self._movers_cb, 10)
        self.leader_pub = self.create_publisher(PerceptionLeader, '/perception/leader', 10)
        self.obstacles_pub = self.create_publisher(PerceptionObstacleArray, '/perception/obstacles', 10)
        self.scan_pub = self.create_publisher(LaserScan, '/perception/scan', 10)
        rate = self.get_parameter('rate').value
        if self.model == 'ideal':
            self.create_timer(1.0 / rate, self._publish_perception)
            self.create_timer(1.0 / self.get_parameter('scan_rate').value, self._publish_scan)
            self.get_logger().info(
                f'fake_perception started (ideal obstacles): lidar {params.lidar_fov_deg:.0f} deg '
                f'{params.lidar_range_max:.0f} m, camera {params.camera_fov_deg:.0f} deg '
                f'{params.camera_range_max:.0f} m, noise x{params.noise_scale}')
        elif self.model == 'camera':
            self.create_timer(1.0 / camera_rate, self._camera_only)
            self.get_logger().info(
                f'fake_perception started (camera only): {camera_rate:.0f} Hz '
                f'{params.camera_fov_deg:.0f} deg {params.camera_range_max:.0f} m, people and '
                f'the leader; noise x{params.noise_scale}')
        else:
            self.create_timer(1.0 / camera_rate, self._camera_frame)
            self.create_timer(1.0 / rate, self._lidar_cloud)
            self.get_logger().info(
                f'fake_perception started (lidar_obstacles mimic): cloud {rate:.0f} Hz, '
                f'{mimic.fov_deg:.0f} deg {mimic.range_max:.0f} m, walls in {mimic.chunk_size} m '
                f'pieces; camera {camera_rate:.0f} Hz {params.camera_fov_deg:.0f} deg '
                f'{params.camera_range_max:.0f} m; noise x{params.noise_scale}')

    def _odom_cb(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        self._robot = (p.x, p.y, yaw_of(msg.pose.pose))

    def _track(self, prefix, msg: PoseArray):
        t = stamp_seconds(msg.header)
        poses = []
        for i, pose in enumerate(msg.poses):
            x, y = pose.position.x, pose.position.y
            poses.append((x, y, yaw_of(pose), self.tracker.update((prefix, i), x, y, t)))
        return poses

    def _people_cb(self, msg: PoseArray) -> None:
        self._people = self._track('person', msg)

    def _movers_cb(self, msg: PoseArray) -> None:
        self._movers = self._track('mover', msg)

    def _entities(self):
        w = self.world
        entities = [Entity(w.static_id(i), 'static', shape)
                    for i, shape in enumerate(w.static_shapes)]
        if len(self._movers) == len(w.movers):
            shapes = w.mover_shapes([(x, y, yaw) for x, y, yaw, _ in self._movers])
            entities += [Entity(w.mover_id(i), 'mover', shape, velocity=m[3])
                         for i, (shape, m) in enumerate(zip(shapes, self._movers))]
        shapes = w.people_shapes(self._people)
        entities += [Entity(w.person_id(i), 'person', shape, leader=i == w.leader_index,
                            velocity=p[3])
                     for i, (shape, p) in enumerate(zip(shapes, self._people))]
        return entities

    def _publish_perception(self) -> None:
        if self._robot is None:
            return
        now = self.get_clock().now()
        t = now.nanoseconds * 1e-9
        detections = self.perception.detect(self._robot, self._entities(), t)
        leader, obstacles = self.leader_tracker.update(detections, self.leader_id, self._robot, t)
        self._send_leader(leader, now)
        self._send_obstacles(obstacles, now)

    # ---- lidar_obstacles mimic ----

    def _camera_frame(self) -> None:
        """One camera frame: the leader and the other people the camera identifies."""
        if self._robot is None:
            return
        now = self.get_clock().now()
        t = now.nanoseconds * 1e-9
        seen = [d for d in self.perception.detect(self._robot, self._entities(), t)
                if d.sensors & SENSOR_CAMERA and d.class_id in (CLASS_PERSON, CLASS_LEADER)]
        leader, people = self.leader_tracker.update(seen, self.leader_id, self._robot, t)
        self._camera = (leader, people)
        # The fused leader: its point from the lidar cluster under it, as lidar_obstacles does.
        if leader.status == VISIBLE:
            cluster = self._nearest_cluster(leader.closest_point, leader.position_uncertainty)
            if cluster is not None:
                leader.closest_point = cluster.closest
                leader.position_uncertainty = self.mimic.lidar_sigma(cluster.closest)
        self._send_leader(leader, now)

    def _camera_only(self) -> None:
        """What perception_node (the camera part) publishes: the leader and the people the camera
        identifies, nothing from the lidar. Remap to /perception/camera/* for lidar_graph."""
        if self._robot is None:
            return
        now = self.get_clock().now()
        t = now.nanoseconds * 1e-9
        seen = [d for d in self.perception.detect(self._robot, self._entities(), t)
                if d.sensors & SENSOR_CAMERA and d.class_id in (CLASS_PERSON, CLASS_LEADER)]
        leader, people = self.leader_tracker.update(seen, self.leader_id, self._robot, t)
        self._send_leader(leader, now)
        self._send_obstacles(people, now)

    def _nearest_cluster(self, point, sigma):
        return self.mimic.nearest(point, sigma)  # only looked at: the cloud's fusion owns them

    def _lidar_cloud(self) -> None:
        """One L1 cloud: clusters, fused with the last camera frame; obstacles and scan."""
        if self._robot is None:
            return
        now = self.get_clock().now()
        t = now.nanoseconds * 1e-9
        m = self.mimic
        m.add_cloud(self._robot, [e.shape for e in self._entities()], t)
        m.cluster(self._robot)
        leader, people = self._camera
        # The leader's cluster is the leader, not an obstacle (also shortly after it is lost).
        if leader.status == VISIBLE:
            m.take(leader.closest_point, leader.position_uncertainty)
        elif leader.status == LOST and leader.lost_duration <= m.p.leader_hold_time:
            m.take(leader.last_known_point, leader.position_uncertainty)
        end = leader.last_known_point
        obstacles = []
        for o in people:  # camera people, enriched with their cluster
            cluster = m.take(o.closest_point, o.position_uncertainty)
            if cluster is None:
                obstacles.append(o)  # out of lidar range or hidden: passed through
                continue
            los = line_of_sight_to(cluster, end) if all(map(math.isfinite, end)) \
                else (math.nan, math.nan)
            obstacles.append(Obstacle(cluster.closest, los, o.velocity,
                                      m.lidar_sigma(cluster.closest), o.velocity_uncertainty))
        for cluster in m.free_clusters():  # lidar only: walls, objects, unseen people
            obstacles.append(Obstacle(cluster.closest, (math.nan, math.nan), (0.0, 0.0),
                                      m.p.static_position_sigma, m.p.static_velocity_sigma))
        self._send_obstacles(obstacles, now)
        bearings, ranges = m.scan()
        self._send_scan(bearings, ranges, now, m.p.range_min, m.p.range_max,
                        1.0 / self.get_parameter('rate').value)

    # ---- messages ----

    def _send_leader(self, leader, now) -> None:
        stamp = now.to_msg()
        msg = PerceptionLeader()
        msg.header.stamp = stamp
        msg.header.frame_id = 'base_link'
        msg.status = leader.status
        msg.closest_point = _point(leader.closest_point)
        msg.velocity = _vector(leader.velocity)
        msg.position_uncertainty = float(leader.position_uncertainty)
        msg.velocity_uncertainty = float(leader.velocity_uncertainty)
        msg.lost_duration = float(leader.lost_duration)
        msg.last_known_point = _point(leader.last_known_point)
        self.leader_pub.publish(msg)

    def _send_obstacles(self, obstacles, now) -> None:
        stamp = now.to_msg()
        array = PerceptionObstacleArray()
        array.header.stamp = stamp
        array.header.frame_id = 'base_link'
        for o in obstacles:
            out = PerceptionObstacle()
            out.closest_point = _point(o.closest_point)
            out.line_of_sight_point = _point(o.line_of_sight_point)
            out.velocity = _vector(o.velocity)
            out.position_uncertainty = float(o.position_uncertainty)
            out.velocity_uncertainty = float(o.velocity_uncertainty)
            out.is_person = bool(o.is_person)
            array.obstacles.append(out)
        self.obstacles_pub.publish(array)

    def _publish_scan(self) -> None:
        if self._robot is None:
            return
        p = self.perception.p
        shapes = [e.shape for e in self._entities()]
        bearings, ranges = self.perception.scan(self._robot, shapes)
        self._send_scan(bearings, ranges, self.get_clock().now(), p.lidar_range_min,
                        p.lidar_range_max, 1.0 / self.get_parameter('scan_rate').value)

    def _send_scan(self, bearings, ranges, now, range_min, range_max, period) -> None:
        msg = LaserScan()
        msg.header.stamp = now.to_msg()
        msg.header.frame_id = 'base_link'
        msg.angle_min = float(bearings[0])
        msg.angle_increment = float(bearings[1] - bearings[0])
        msg.angle_max = float(bearings[-1])
        msg.scan_time = float(period)
        msg.range_min = float(range_min)
        msg.range_max = float(range_max)
        msg.ranges = ranges.astype(float).tolist()
        self.scan_pub.publish(msg)


def _point(xy):
    return Point(x=float(xy[0]), y=float(xy[1]), z=0.0)


def _vector(xy):
    return Vector3(x=float(xy[0]), y=float(xy[1]), z=0.0)


def main():
    run(FakePerceptionNode)


if __name__ == '__main__':
    main()
