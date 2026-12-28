#pragma once

#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>

// Lightweight ROS-free logging & assert compatibility macros for VINS-Fusion core algorithms.
// Keeps core math, estimator, feature tracker, and factor code decoupled from ROS1/ROS2 logging APIs.

#ifndef ROS_DEBUG
#define ROS_DEBUG(...) do {} while (0)
#endif

#ifndef ROS_DEBUG_STREAM
#define ROS_DEBUG_STREAM(args) do {} while (0)
#endif

#ifndef ROS_INFO
#define ROS_INFO(...) do { std::fprintf(stdout, "[INFO] [vins]: "); std::fprintf(stdout, __VA_ARGS__); std::fprintf(stdout, "\n"); std::fflush(stdout); } while (0)
#endif

#ifndef ROS_WARN
#define ROS_WARN(...) do { std::fprintf(stderr, "[WARN] [vins]: "); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)
#endif

#ifndef ROS_ERROR
#define ROS_ERROR(...) do { std::fprintf(stderr, "[ERROR] [vins]: "); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)
#endif

#ifndef ROS_INFO_STREAM
#define ROS_INFO_STREAM(args) do { std::ostringstream _vins_oss; _vins_oss << args; std::fprintf(stdout, "[INFO] [vins]: %s\n", _vins_oss.str().c_str()); std::fflush(stdout); } while (0)
#endif

#ifndef ROS_WARN_STREAM
#define ROS_WARN_STREAM(args) do { std::ostringstream _vins_oss; _vins_oss << args; std::fprintf(stderr, "[WARN] [vins]: %s\n", _vins_oss.str().c_str()); } while (0)
#endif

#ifndef ROS_ERROR_STREAM
#define ROS_ERROR_STREAM(args) do { std::ostringstream _vins_oss; _vins_oss << args; std::fprintf(stderr, "[ERROR] [vins]: %s\n", _vins_oss.str().c_str()); } while (0)
#endif

#ifndef ROS_WARN_ONCE
#define ROS_WARN_ONCE(...) do { static bool _vins_once = false; if (!_vins_once) { _vins_once = true; ROS_WARN(__VA_ARGS__); } } while (0)
#endif

#ifndef ROS_INFO_STREAM_THROTTLE
#define ROS_INFO_STREAM_THROTTLE(period_sec, args) do { \
    static auto _vins_last_tp = std::chrono::steady_clock::time_point::min(); \
    const auto _vins_now = std::chrono::steady_clock::now(); \
    if (_vins_last_tp == std::chrono::steady_clock::time_point::min() || \
        std::chrono::duration<double>(_vins_now - _vins_last_tp).count() >= (period_sec)) { \
        _vins_last_tp = _vins_now; \
        ROS_INFO_STREAM(args); \
    } \
} while (0)
#endif

#ifndef ROS_WARN_STREAM_THROTTLE
#define ROS_WARN_STREAM_THROTTLE(period_sec, args) do { \
    static auto _vins_last_tp = std::chrono::steady_clock::time_point::min(); \
    const auto _vins_now = std::chrono::steady_clock::now(); \
    if (_vins_last_tp == std::chrono::steady_clock::time_point::min() || \
        std::chrono::duration<double>(_vins_now - _vins_last_tp).count() >= (period_sec)) { \
        _vins_last_tp = _vins_now; \
        ROS_WARN_STREAM(args); \
    } \
} while (0)
#endif

#ifndef ROS_ASSERT
#define ROS_ASSERT(cond) assert(cond)
#endif

#ifndef ROS_BREAK
#define ROS_BREAK() do { std::fprintf(stderr, "[FATAL] [vins]: ROS_BREAK triggered at %s:%d\n", __FILE__, __LINE__); std::abort(); } while (0)
#endif
