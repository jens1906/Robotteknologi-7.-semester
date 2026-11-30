"""Start lidar_graph_node alone (perception_node must publish on /perception/camera/*, see perception_fused.launch.py).

    ros2 launch lidar_graph lidar_graph.launch.py
    ros2 launch lidar_graph lidar_graph.launch.py useSimTime:=true          # bag played with --clock
    ros2 launch lidar_graph lidar_graph.launch.py paramsFile:=/path/to.yaml
    ros2 launch lidar_graph lidar_graph.launch.py useSimTime:=true abTest:=true
        # outputs on /lidar_graph/* instead of /perception/*, so it runs next to lidar_obstacles on the same bag
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# Outputs moved for abTest:=true (inputs stay, so both nodes read the same cloud, odometry and camera).
AB_REMAPPINGS = [(f'/perception/{topic}', f'/lidar_graph/{topic}') for topic in
                 ('leader', 'obstacles_static', 'obstacles_combined', 'scan', 'lidar_markers', 'debug')]


def generate_launch_description():
    # Folder where this package's config files are installed.
    share = get_package_share_directory('lidar_graph')
    parameters = [LaunchConfiguration('paramsFile'),
                  {'use_sim_time': LaunchConfiguration('useSimTime')}]

    def MakeNode(remappings, condition):
        return Node(package='lidar_graph', executable='lidar_graph_node', name='lidar_graph', output='screen',
                    parameters=parameters, remappings=remappings, condition=condition)

    return LaunchDescription([
        DeclareLaunchArgument('paramsFile', default_value=os.path.join(share, 'config', 'lidar_graph_params.yaml'),
                              description='lidar_graph parameters'),
        DeclareLaunchArgument('useSimTime', default_value='false', description='use /clock'),
        DeclareLaunchArgument('abTest', default_value='false', description='publish on /lidar_graph/* instead'),
        MakeNode([], UnlessCondition(LaunchConfiguration('abTest'))),
        MakeNode(AB_REMAPPINGS, IfCondition(LaunchConfiguration('abTest'))),
    ])
