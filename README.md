# VINS-Fusion (ROS 2 Jazzy + L1/L2 Optimization)

Runtime-focused ROS 2 Jazzy port of VINS-Fusion for DiffAero (x86_64 & ARM64), migrated to Ceres 2.2 (`ceres::Manifold`) and native PX4 uXRCE-DDS (`MicroXRCEAgent` + `px4_sensor_bridge`).

## Launch

```bash
ros2 launch vins up.launch.py fcu_dev:=/dev/ttyS6 fcu_baud:=921600
# Standalone estimator launch
ros2 launch vins fast_drone_250.launch.py
```

Default config files live under `config/` (`fast_drone_250.yaml`, `left.yaml`, `right.yaml`) and can be overridden via `config_file:=...`.

## Architecture & Optimizations

- **`camera_models`**: runtime camera model library (pinhole, MEI, Kannala-Brandt, equirectangular).
- **`vins_estimator`** (`vins_lib` + `vins_node`):
  - Front-end (`src/featureTracker/`): NEON-vectorized GFTT (`fast_gftt_neon.h`), pyramidal LK optical flow (`fast_pyrlk_neon.h`, default on ARM64 with OpenCV fallback on x86_64), precomputed undistortion LUT (`undistort_lut.h`), and optional Mali OpenGL ES 3.1 compute GFTT (`rkgpu_gftt.{h,cpp}`, `-DVINS_ENABLE_RKGPU=ON`).
  - Back-end (`src/estimator/`, `src/factor/`): fast Schur-complement solver (`fast_vins_solver.h`) and optimized marginalization (`marginalization_factor.cpp`).
  - Utilities (`src/utility/`): ROS-decoupled logging (`vins_log.h`) and lightweight timing profiler (`vins_profiler.h`).
  - ARM64 CPU tuning defaults to generic ARMv8-A (`-DVINS_ARM64_CPU=""`); pass `-DVINS_ARM64_CPU=native` (or a specific core target) when tuning for a single board.

## Build & Test

```bash
colcon build --packages-select camera_models vins \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
ctest --test-dir build/vins --output-on-failure
```

Loop closure, global fusion, offline calibration, KITTI tools, and media assets remain intentionally excluded; see `RUNTIME_DISTRIBUTION.md`.
