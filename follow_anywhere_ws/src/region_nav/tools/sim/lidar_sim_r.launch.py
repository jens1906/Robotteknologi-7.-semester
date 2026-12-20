"""Copy of 2dSim/src/go2_sim2d/launch/lidar_sim.launch.py with the sim robot's radius from $ROBOT_RADIUS (default 0.35).

The 2D sim feeding the real lidar node: sim2d + fake_cloud + camera-only fake_perception
(+ lidar_graph from follow_anywhere_ws, + the viewer showing lidar_graph's output).

  ros2 launch go2_sim2d lidar_sim.launch.py world:=office
  ros2 launch go2_sim2d lidar_sim.launch.py world:=plaza lidar_graph:=false   # cloud only
  ros2 launch go2_sim2d lidar_sim.launch.py lidar_params:=/path/to/lidar_graph_params.yaml

Topics: /utlidar/cloud_base (fake_cloud) and /utlidar/robot_odom (sim2d) in,
/perception/camera/leader + /perception/camera/obstacles (fake_perception, camera model) in,
lidar_graph's /perception/leader, /perception/obstacles_combined, /perception/scan out.
The viewer draws lidar_graph's leader, combined obstacles and scan over the ground truth.
lidar_graph:=true needs follow_anywhere_ws (lidar_graph) built and sourced.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def lidar_graph_node(context):
    """lidar_graph_node, looked up only when lidar_graph:=true (the sim runs without it)."""
    if LaunchConfiguration('lidar_graph').perform(context).lower() not in ('true', '1'):
        return []
    params = LaunchConfiguration('lidar_params').perform(context) or os.path.join(
        get_package_share_directory('lidar_graph'), 'config', 'lidar_graph_params.yaml')
    return [Node(package='lidar_graph', executable='lidar_graph_node', name='lidar_graph',
                 output='screen', parameters=[params])]


def generate_launch_description():
    world = LaunchConfiguration('world')
    seed = ParameterValue(LaunchConfiguration('seed'), value_type=int)
    noise = ParameterValue(LaunchConfiguration('noise_scale'), value_type=float)
    perception = os.path.join(get_package_share_directory('go2_sim2d'), 'config',
                              'perception.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('world', default_value='office',
                              description='Scene in go2_scenarios/scenes'),
        DeclareLaunchArgument('seed', default_value='-1', description='>= 0: repeatable noise'),
        DeclareLaunchArgument('noise_scale', default_value='1.0',
                              description='Scales cloud and camera noise (0 = exact)'),
        DeclareLaunchArgument('viewer', default_value='true'),
        DeclareLaunchArgument('lidar_graph', default_value='true',
                              description='Start lidar_graph_node on the fake cloud'),
        DeclareLaunchArgument('lidar_params', default_value='',
                              description='lidar_graph parameter file (default: its own)'),
        DeclareLaunchArgument('odom_drift', default_value='0.0',
                              description='Relative velocity error integrated into odometry'),

        Node(package='go2_sim2d', executable='sim2d', name='sim2d', output='screen',
             parameters=[{"world": world, "robot_radius": float(os.environ.get("ROBOT_RADIUS", "0.35")),
                          'odom_drift': ParameterValue(LaunchConfiguration('odom_drift'),
                                                       value_type=float)}]),
        Node(package='go2_sim2d', executable='fake_cloud', name='fake_cloud', output='screen',
             parameters=[{"world": world, 'seed': seed, 'noise_scale': noise}]),
        # The camera part only, on the topics lidar_graph reads.
        Node(package='go2_sim2d', executable='fake_perception', name='fake_perception',
             output='screen',
             parameters=[perception, {'world': world, 'seed': seed, 'noise_scale': noise,
                                      'obstacle_model': 'camera'}],
             remappings=[('/perception/leader', '/perception/camera/leader'),
                         ('/perception/obstacles', '/perception/camera/obstacles')]),
        OpaqueFunction(function=lidar_graph_node),
        Node(package='go2_sim2d', executable='viewer', name='sim2d_viewer', output='screen',
             parameters=[perception, {'world': world}],
             remappings=[('/perception/obstacles', '/perception/obstacles_combined')],
             condition=IfCondition(LaunchConfiguration('viewer'))),
    ])
