"""Perception with the free region: the camera part (perception package) + region_lidar, and optionally the MPC.

perception_node's /perception/leader and /perception/obstacles are remapped to /perception/camera/*;
region_lidar publishes the fused /perception/leader, /perception/obstacles_*, /perception/scan and
/perception/free_region (what region_follower drives in). Same as lidar_graph's perception_fused.launch.py,
with region_lidar in place of lidar_graph_node.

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
    use_sim_time = LaunchConfiguration('useSimTime')

    # Camera part, its two outputs renamed to /perception/camera/* (only inside this group).
    camera_part = GroupAction([
        SetRemap(src='/perception/leader', dst='/perception/camera/leader'),
        SetRemap(src='/perception/obstacles', dst='/perception/camera/obstacles'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('perception'), 'launch', 'perception.launch.py'))),
    ])

    lidar_part = Node(
        package='region_nav', executable='region_lidar', name='region_lidar', output='screen',
        parameters=[{'use_sim_time': use_sim_time}])   # its configuration is in region_lidar.cpp

    follower = Node(
        package='region_nav', executable='region_follower', name='region_follower', output='screen',
        parameters=[{'use_sim_time': use_sim_time}], condition=IfCondition(LaunchConfiguration('follow')))

    return LaunchDescription([
        DeclareLaunchArgument('useSimTime', default_value='false', description='use /clock'),
        DeclareLaunchArgument('follow', default_value='false', description='also start region_follower'),
        camera_part,
        lidar_part,
        follower,
    ])
