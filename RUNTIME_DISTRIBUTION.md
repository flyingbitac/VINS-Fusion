# Runtime distribution

This checkout is based on `be89b0aae84b05fe0f0532920370cd08a0570d2b`
and is scoped to `roslaunch vins up.launch`.

It retains the VINS estimator, its CPU/RK-GPU feature tracker, the runtime
camera-model library, the two launch files, and the default Fast-Drone-250
configuration/calibration files. Loop closure, global fusion, offline camera
calibration, KITTI tools, benchmarks, Docker helpers, and their data assets are
intentionally omitted.
