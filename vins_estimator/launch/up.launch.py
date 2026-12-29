import atexit
import os
import tempfile
import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    GroupAction,
    IncludeLaunchDescription,
    OpaqueFunction,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetRemap


def _parse_bool_to_int(val: str) -> int:
    s = str(val).strip().lower()
    if s in ('1', 'true', 'yes', 'on'):
        return 1
    if s in ('0', 'false', 'no', 'off'):
        return 0
    return int(s)


def _cleanup_temp_file(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _launch_setup(context, *args, **kwargs):
    vins_share = get_package_share_directory('vins')
    bfc_share = get_package_share_directory('basic_flight_control')
    realsense_share = get_package_share_directory('realsense2_camera')

    vins_config_file = LaunchConfiguration('config_file').perform(context)
    pose_bridge_config = LaunchConfiguration('pose_bridge_config').perform(context).strip()
    if not pose_bridge_config:
        pose_bridge_config = os.path.join(bfc_share, 'config', 'pose_bridge_real.yaml')
    fcu_dev = LaunchConfiguration('fcu_dev').perform(context)
    fcu_baud = LaunchConfiguration('fcu_baud').perform(context)
    fmu_ns = LaunchConfiguration('fmu_ns').perform(context)
    use_uxrce_agent = _parse_bool_to_int(
        LaunchConfiguration('use_uxrce_agent').perform(context)
    )
    imu_topic = LaunchConfiguration('imu_topic').perform(context)
    odom_topic = LaunchConfiguration('odom_topic').perform(context)

    width = LaunchConfiguration('width').perform(context)
    height = LaunchConfiguration('height').perform(context)
    fps = LaunchConfiguration('fps').perform(context)
    profile = f'{width},{height},{fps}'

    emitter_enabled = _parse_bool_to_int(LaunchConfiguration('emitter_enabled').perform(context))
    decimation = int(LaunchConfiguration('decimation').perform(context))
    hole_filling = int(LaunchConfiguration('hole_filling').perform(context))
    temporal_smooth_alpha = float(LaunchConfiguration('temporal_smooth_alpha').perform(context))
    exposure = int(LaunchConfiguration('exposure').perform(context))
    gain = int(LaunchConfiguration('gain').perform(context))
    vins_delay = float(LaunchConfiguration('vins_delay').perform(context))

    # Parameters not exposed as top-level CLI args in Jazzy rs_launch.py are passed via config_file.
    extra_rs_params = {
        'depth_module.emitter_enabled': emitter_enabled,
        'depth_module.enable_auto_exposure': False,
        'depth_module.exposure': exposure,
        'depth_module.gain': gain,
        'decimation_filter.enable': True,
        'decimation_filter.filter_magnitude': decimation,
        # Disabled in ROS 2 Jazzy realsense2_camera (v4.59.2): enabling disparity_filter
        # applies Depth-to-Disparity without a matching Disparity-to-Depth transform,
        # emitting unsupported DISPARITY32 frames and dropping all depth output.
        'disparity_filter.enable': False,
        'spatial_filter.enable': True,
        'spatial_filter.filter_magnitude': 2,
        'spatial_filter.filter_smooth_delta': 20,
        'spatial_filter.holes_fill': 0,
        'spatial_filter.filter_smooth_alpha': 0.5,
        'temporal_filter.enable': True,
        'temporal_filter.filter_smooth_delta': 20,
        'temporal_filter.holes_fill': 3,
        'temporal_filter.filter_smooth_alpha': temporal_smooth_alpha,
        'hole_filling_filter.enable': True,
        'hole_filling_filter.holes_fill': hole_filling,
    }
    fd, rs_param_file = tempfile.mkstemp(prefix='vins_realsense_params_', suffix='.yaml')
    atexit.register(_cleanup_temp_file, rs_param_file)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        yaml.safe_dump(extra_rs_params, f, sort_keys=True)

    actions = []

    # 1. PX4 native uXRCE-DDS serial agent + px4_sensor_bridge (/px4/imu/data + /px4/odometry)
    if use_uxrce_agent:
        actions.append(
            ExecuteProcess(
                cmd=[
                    'MicroXRCEAgent',
                    'serial',
                    '--dev',
                    fcu_dev,
                    '-b',
                    str(fcu_baud),
                ],
                output='screen',
            )
        )

    actions.append(
        Node(
            package='basic_flight_control',
            executable='px4_sensor_bridge',
            name='px4_sensor_bridge',
            output='screen',
            parameters=[
                {
                    'fmu_ns': fmu_ns,
                    'imu_topic': imu_topic,
                    'odom_topic': odom_topic,
                }
            ],
        )
    )

    bridge_launch_args = {
        'node_name': 'bridge_pose',
        'config_file': pose_bridge_config,
        'use_sim_time': 'false',
    }
    if fmu_ns.strip():
        bridge_launch_args['fmu_ns'] = fmu_ns.strip()
    actions.append(
        GroupAction(
            scoped=True,
            actions=[
                IncludeLaunchDescription(
                    PythonLaunchDescriptionSource(
                        os.path.join(bfc_share, 'launch', 'bridge_pose.launch.py')
                    ),
                    launch_arguments=bridge_launch_args.items(),
                )
            ],
        )
    )

    # 2. RealSense D455 via native ROS 2 rs_launch.py parameters (scoped so
    # rs_launch.py's config_file argument cannot clobber VINS's config_file).
    realsense_launch = GroupAction(
        scoped=True,
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(realsense_share, 'launch', 'rs_launch.py')
                ),
                launch_arguments={
                    'camera_namespace': '',
                    'camera_name': 'camera',
                    'serial_no': "''",
                    'json_file_path': "''",
                    'config_file': rs_param_file,
                    'enable_depth': LaunchConfiguration('enable_depth'),
                    'enable_color': LaunchConfiguration('enable_color'),
                    'enable_infra1': 'true',
                    'enable_infra2': 'true',
                    'enable_gyro': LaunchConfiguration('enable_gyro'),
                    'enable_accel': LaunchConfiguration('enable_accel'),
                    'pointcloud.enable': LaunchConfiguration('enable_pointcloud'),
                    'enable_sync': LaunchConfiguration('enable_sync'),
                    'depth_module.depth_profile': profile,
                    'depth_module.infra_profile': profile,
                    'rgb_camera.color_profile': profile,
                    'depth_module.enable_auto_exposure': 'false',
                    'depth_module.exposure': str(exposure),
                    'depth_module.gain': str(gain),
                    'decimation_filter.enable': 'true',
                    'decimation_filter.filter_magnitude': str(decimation),
                    'disparity_filter.enable': 'false',
                    'spatial_filter.enable': 'true',
                    'temporal_filter.enable': 'true',
                    'hole_filling_filter.enable': 'true',
                    'tf_prefix': 'camera',
                }.items(),
            )
        ],
    )
    actions.append(realsense_launch)

    # 3. Delayed VINS-Fusion startup (replaces ROS 1 timed_roslaunch)
    vins_launch = TimerAction(
        period=vins_delay,
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(vins_share, 'launch', 'fast_drone_250.launch.py')
                ),
                launch_arguments={
                    'config_file': vins_config_file,
                    'max_cnt': LaunchConfiguration('vins_feat_cnt'),
                    'show_track': LaunchConfiguration('vins_show_track'),
                    'image_height': LaunchConfiguration('vins_height'),
                    'image_width': LaunchConfiguration('vins_width'),
                    'frontend_backend': LaunchConfiguration('frontend_backend'),
                    'rkgpu_timing': LaunchConfiguration('rkgpu_timing'),
                    'image_queue_limit': LaunchConfiguration('image_queue_limit'),
                }.items(),
            )
        ],
    )
    actions.append(GroupAction(actions=[
        SetRemap(src='/px4/imu/data', dst=LaunchConfiguration('imu_topic')),
        vins_launch,
    ]))

    return actions


def generate_launch_description():
    vins_share = get_package_share_directory('vins')
    bfc_share = get_package_share_directory('basic_flight_control')
    default_config = os.path.join(vins_share, 'config', 'fast_drone_250.yaml')
    default_pose_bridge_config = os.path.join(
        bfc_share, 'config', 'pose_bridge_real.yaml'
    )

    return LaunchDescription([
        DeclareLaunchArgument('fcu_dev', default_value='/dev/ttyS6'),
        DeclareLaunchArgument('fcu_baud', default_value='921600'),
        DeclareLaunchArgument(
            'fmu_ns', default_value=os.environ.get('DIFFAERO_PX4_NS', '')
        ),
        DeclareLaunchArgument('use_uxrce_agent', default_value='true'),
        DeclareLaunchArgument(
            'pose_bridge_config', default_value=default_pose_bridge_config
        ),
        DeclareLaunchArgument('imu_topic', default_value='/px4/imu/data'),
        DeclareLaunchArgument('odom_topic', default_value='/px4/odometry'),
        DeclareLaunchArgument('vins_feat_cnt', default_value='150'),
        DeclareLaunchArgument('vins_show_track', default_value='0'),
        DeclareLaunchArgument('vins_width', default_value='640'),
        DeclareLaunchArgument('vins_height', default_value='480'),
        DeclareLaunchArgument('config_file', default_value=default_config),
        DeclareLaunchArgument('emitter_enabled', default_value='false'),
        DeclareLaunchArgument('vins_delay', default_value='3.0'),
        DeclareLaunchArgument('frontend_backend', default_value='auto'),
        DeclareLaunchArgument('rkgpu_timing', default_value='false'),
        DeclareLaunchArgument('image_queue_limit', default_value='30'),
        DeclareLaunchArgument('width', default_value='640'),
        DeclareLaunchArgument('height', default_value='480'),
        DeclareLaunchArgument('fps', default_value='30'),
        DeclareLaunchArgument('enable_depth', default_value='true'),
        DeclareLaunchArgument('enable_color', default_value='false'),
        DeclareLaunchArgument('enable_fisheye', default_value='false'),
        DeclareLaunchArgument('enable_gyro', default_value='false'),
        DeclareLaunchArgument('enable_accel', default_value='false'),
        DeclareLaunchArgument('enable_pointcloud', default_value='false'),
        DeclareLaunchArgument('enable_sync', default_value='false'),
        DeclareLaunchArgument('decimation', default_value='2'),
        DeclareLaunchArgument('hole_filling', default_value='1'),
        DeclareLaunchArgument('temporal_smooth_alpha', default_value='0.8'),
        # stereo module manual exposure: auto exposure is always disabled, tune
        # exposure (us) and gain here per unit/lighting
        DeclareLaunchArgument('exposure', default_value='16000'),
        DeclareLaunchArgument('gain', default_value='16'),
        OpaqueFunction(function=_launch_setup),
    ])
