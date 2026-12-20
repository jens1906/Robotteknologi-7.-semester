# Convex obstacle-free region around the robot, from the lidar hit grid (region_nav's lidar_region_node):
# the intersection of up to Z half-planes, h_i(p) = normal_i . p - offset_i >= 0. Replaces the obstacle list for
# navigation. Lines come from a rectangle grown in the occupied cells (seed), then IRIS iterations (separating lines,
# max-area inscribed ellipse).
# header.stamp: time of the camera image (as PerceptionObstacleArray). header.frame_id: base_link at that time.
# Units: m, rad.

std_msgs/Header header
bool valid                                 # false: no region could be built (no lidar)
PerceptionHalfPlane[] half_planes          # the region; the robot (origin) is on the free side of each
PerceptionObstacle[] moving_obstacles      # nearest people / moving obstacles (not in the region: the MPC predicts them)
geometry_msgs/Point[] polygon              # corners of the region clipped to the lidar window, counter-clockwise (display)
geometry_msgs/Point[4] rectangle           # the grown seed rectangle (display)
geometry_msgs/Point ellipse_center         # last inscribed ellipse {center + C u : |u| <= 1} (display)
float64[3] ellipse_shape                   # C as c11, c12, c22
uint8 iterations                           # IRIS iterations that gave the region; 0 = the rectangle itself
bool leader_inside                         # the region holds the leader, so the whole robot -> leader line of sight
float64 odom_x                             # pose of base_link in odom at header.stamp, to move the lines to a later pose
float64 odom_y
float64 odom_yaw
