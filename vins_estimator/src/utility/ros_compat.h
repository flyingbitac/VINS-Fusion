#pragma once

#include <cmath>
#include <cstdint>
#include <builtin_interfaces/msg/time.hpp>
#include <rclcpp/rclcpp.hpp>

inline rclcpp::Logger vinsLogger()
{
    return rclcpp::get_logger("vins_fusion");
}

inline rclcpp::Clock &vinsClock()
{
    static rclcpp::Clock clock(RCL_STEADY_TIME);
    return clock;
}

inline builtin_interfaces::msg::Time toRosTime(double t)
{
    builtin_interfaces::msg::Time stamp;
    if (!std::isfinite(t) || t < 0.0)
    {
        t = 0.0;
    }
    const int64_t ns = static_cast<int64_t>(std::llround(t * 1e9));
    stamp.sec = static_cast<int32_t>(ns / 1000000000LL);
    stamp.nanosec = static_cast<uint32_t>(ns % 1000000000LL);
    return stamp;
}

inline double fromRosTime(const builtin_interfaces::msg::Time &stamp)
{
    return static_cast<double>(stamp.sec) + static_cast<double>(stamp.nanosec) * 1e-9;
}
