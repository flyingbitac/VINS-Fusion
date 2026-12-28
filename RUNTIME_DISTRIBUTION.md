# Runtime Distribution Scope

This ROS 2 Jazzy runtime distribution is scoped to onboard stereo-inertial localization (`ros2 launch vins up.launch.py` / `fast_drone_250.launch.py`).

Retained components:
- `camera_models`: runtime camera projection & distortion models.
- `vins_estimator`: VINS stereo-inertial estimator, CPU/NEON & optional RK-GPU feature tracker, fast Schur-complement solver, unit tests (`test_l1_math`, `test_fast_gftt`, `test_fast_pyrlk`), and ROS 2 launch files.
- `config/`: default Fast-Drone-250 stereo-IMU configs (`fast_drone_250.yaml`, `left.yaml`, `right.yaml`).

Intentionally excluded: `loop_fusion`, `global_fusion`, offline camera calibration, KITTI dataset utilities, Docker helpers, and media assets.
