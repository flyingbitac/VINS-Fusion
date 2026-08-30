# RK3588 GLES hybrid frontend

The `rkgpu` branch keeps every PyrLK path on OpenCV CPU and optionally runs only
Shi-Tomasi/GFTT response generation on the RK3588 Mali-G610 GPU.

## Runtime parameters

- `frontend_backend:=auto` (default): try GLES once, then permanently fall back
  to CPU after any initialization or execution error.
- `frontend_backend:=rkgpu`: request GLES, with the same safe CPU fallback.
- `frontend_backend:=cpu`: do not create an EGL context.
- `rkgpu_timing:=true`: print throttled response, selection and total GFTT time.
- `image_queue_limit:=30`: cap each camera callback queue and discard the oldest
  frames under sustained overload. Drops are reported with throttled warnings.

The default camera profile remains stereo IR `640x480@30` with `max_cnt=150`.

## RK3588 container

The existing Focal image contains Mesa 21, which has no Panthor driver. Build the
derived image on ROCK 5C so Mesa and libdrm are compiled against the container's
glibc:

```bash
cd /path/to/VINS-Fusion
docker build -t vins-rkgpu:rk3588 -f docker/Dockerfile.rk3588 .
VINS_OUTPUT_DIR=$HOME/.ros/outputs ./docker/run_rk3588.sh bash
```

`run_rk3588.sh` intentionally uses `--privileged` and maps the host `/dev`, as
required by the existing ROCK 5C camera/PX4 deployment. Run only the locally
built, trusted image on the fixed rig; this grants container root access to all
host devices and is not an isolation boundary.

Inside the container, launch VINS and check its first detector message:

```bash
roslaunch vins up.launch frontend_backend:=auto rkgpu_timing:=true
# Expected: RK GPU GFTT enabled; renderer=Mali-G610 (Panfrost)
```

The renderer must contain `Mali-G610`; software renderers such as llvmpipe and
softpipe are rejected and trigger CPU fallback.

## Standalone camera benchmark

With the RealSense node publishing the left infrared stream:

```bash
rosrun vins rkgpu_gftt_benchmark _frames:=1000 \
  _topic:=/camera/infra1/image_rect_raw _max_cnt:=150 _min_dist:=30
```

The final line starts with `RKGPU_BENCHMARK_RESULT` and reports CPU/GPU P50,
GPU P95, point repeatability and maximum point-count difference.

## ROCK 5C fixed-rig results

The following checks used a real D455 stereo IR stream at `640x480@30`, PX4
`/mavros/imu/data_raw`, Mesa 24.2.8 and `Mali-G610 (Panfrost)`:

- 1,000-frame steady-state GFTT A/B (initial EGL/buffer setup excluded): CPU
  P50 14.13 ms, GPU P50 8.32 ms (41.1% lower),
  GPU P95 8.64 ms, 1 px repeatability P05 100%, maximum point-count
  difference 0.
- CPU and GPU replay of the same 64-second fixed-rig bag both produced 864
  states. Position difference RMSE was 2.17 mm (max 7.44 mm). Orientation
  difference RMSE was 1.83 degrees on this unobservable static sequence.
- A one-minute live GPU run completed with no fallback, GL error, process death,
  queue-overflow warning or NaN/out-of-bounds report. RSS was 96 MB at the
  one-minute sample. A separate CPU control stayed near 59-60 MB for five
  minutes.
- Starting without `/dev/dri` caused one permanent CPU fallback and continued
  processing; explicit `frontend_backend:=cpu` did not initialize EGL.

The recorded bag, logs and temporary calibration artifacts are intentionally not
part of the repository.

## Safety and limitations

- CPU fallback is intentionally permanent for the process after the first GPU
  error, so repeated driver failures cannot stall the tracking loop.
- This branch does not move temporal, reverse or stereo optical flow to GPU.
- Fixed-rig testing validates timing and stability only. It does not approve
  flight use; motion data and ATE/RPE validation are still required.
