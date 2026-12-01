import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    useSimTime = LaunchConfiguration('useSimTime')

    perceptionFused = IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(
        get_package_share_directory('lidar_graph'), 'launch', 'perception_fused.launch.py')))

    leaderSearch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('leader_search'), 'launch', 'leader_search.launch.py')),
        launch_arguments={'use_sim_time': useSimTime}.items())

    evaluation = Node(package='perception', executable='evaluation_node', name='evaluation_node', output='screen',
                      parameters=[{'use_sim_time': useSimTime}])

    webViewer = Node(package='web_viewer', executable='web_viewer', name='web_viewer', output='screen',
                     parameters=[{'use_sim_time': useSimTime}])

    return LaunchDescription([
        DeclareLaunchArgument('useSimTime', default_value='false', description='use /clock'),
        perceptionFused,
        leaderSearch,
        evaluation,
        webViewer,
    ])
