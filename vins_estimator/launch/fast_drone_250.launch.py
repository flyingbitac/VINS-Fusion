import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    vins_share = get_package_share_directory('vins')
    default_config = os.path.join(vins_share, 'config', 'fast_drone_250.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('max_cnt', default_value='150'),
        DeclareLaunchArgument('show_track', default_value='1'),
        DeclareLaunchArgument('image_height', default_value='480'),
        DeclareLaunchArgument('image_width', default_value='640'),
        DeclareLaunchArgument('frontend_backend', default_value='auto'),
        DeclareLaunchArgument('rkgpu_timing', default_value='false'),
        DeclareLaunchArgument('image_queue_limit', default_value='30'),
        DeclareLaunchArgument('config_file', default_value=default_config),
        Node(
            package='vins',
            executable='vins_node',
            name='vins_fusion',
            output='screen',
            arguments=[LaunchConfiguration('config_file')],
            parameters=[{
                'max_cnt': ParameterValue(LaunchConfiguration('max_cnt'), value_type=int),
                'show_track': ParameterValue(LaunchConfiguration('show_track'), value_type=int),
                'image_height': ParameterValue(LaunchConfiguration('image_height'), value_type=int),
                'image_width': ParameterValue(LaunchConfiguration('image_width'), value_type=int),
                'frontend_backend': ParameterValue(LaunchConfiguration('frontend_backend'), value_type=str),
                'rkgpu_timing': ParameterValue(LaunchConfiguration('rkgpu_timing'), value_type=bool),
                'image_queue_limit': ParameterValue(LaunchConfiguration('image_queue_limit'), value_type=int),
            }],
        ),
    ])
