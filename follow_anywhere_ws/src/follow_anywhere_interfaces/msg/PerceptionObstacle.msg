# One obstacle: a person other than the leader (camera), or a lidar cluster (velocity 0, velocity_uncertainty large, line_of_sight_point NaN). Frame: base_link (x forward, y left), z = 0. Units: m, m/s.

geometry_msgs/Point closest_point          # point of the obstacle nearest the robot
geometry_msgs/Point line_of_sight_point    # point of the obstacle nearest the line camera -> leader; NaN when there is no leader location
geometry_msgs/Vector3 velocity             # 0 when standing still (constant velocity assumed)
float32 position_uncertainty               # m, 1 sigma
float32 velocity_uncertainty               # m/s, 1 sigma; large = velocity unknown
bool is_person                             # a person seen by the camera: may start moving at any time, also while standing
bool is_wall                               # a straight piece of a wall: wall_start and wall_end are valid
geometry_msgs/Point wall_start             # ends of this piece's line; the piece lies on or behind it, seen from the robot
geometry_msgs/Point wall_end
