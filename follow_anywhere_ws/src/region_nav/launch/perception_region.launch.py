"""Perception with the free region: the camera part (perception package) + lidar_region_node, and optionally the MPC.

perception_node's /perception/leader and /perception/obstacles are remapped to /perception/camera/*;
lidar_region_node publishes the fused /perception/leader, /perception/obstacles_*, /perception/scan and
/perception/free_region (what follow_leader_region drives in). Same as lidar_graph's perception_fused.launch.py,
with lidar_region_node in place of lidar_graph_node.

    ros2 launch region_nav perception_region.launch.py
    ros2 launch region_nav perception_region.launch.py startCamera:=false useSimTime:=true   # rosbag with --clock
    ros2 launch region_nav perception_region.launch.py follow:=true                          # also the MPC
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetRemap


def generate_launch_description():
    share = get_package_share_directory('region_nav')
    use_sim_time = LaunchConfiguration('useSimTime')

    # Camera part, its two outputs renamed to /perception/camera/* (only inside this group).
    camera_part = GroupAction([
        SetRemap(src='/perception/leader', dst='/perception/camera/leader'),
        SetRemap(src='/perception/obstacles', dst='/perception/camera/obstacles'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('perception'), 'launch', 'perception.launch.py'))),
    ])

    lidar_part = Node(
        package='region_nav', executable='lidar_region_node', name='lidar_region', output='screen',
        parameters=[LaunchConfiguration('lidarParamsFile'), {'use_sim_time': use_sim_time}])

    follower = Node(
        package='region_nav', executable='follow_leader_region', name='region_follower', output='screen',
        parameters=[{'use_sim_time': use_sim_time}], condition=IfCondition(LaunchConfiguration('follow')))

    return LaunchDescription([
        DeclareLaunchArgument('lidarParamsFile', default_value=os.path.join(share, 'config', 'lidar_region_params.yaml'),
                              description='lidar_region parameters'),
        DeclareLaunchArgument('useSimTime', default_value='false', description='use /clock'),
        DeclareLaunchArgument('follow', default_value='false', description='also start follow_leader_region'),
        camera_part,
        lidar_part,
        follower,
    ])
