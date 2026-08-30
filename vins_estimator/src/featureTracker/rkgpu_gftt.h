#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

struct RkGpuGfttTiming
{
    double response_ms = 0.0;
    double selection_ms = 0.0;
    double total_ms = 0.0;
};

class RkGpuGftt
{
public:
    RkGpuGftt();
    ~RkGpuGftt();

    RkGpuGftt(const RkGpuGftt &) = delete;
    RkGpuGftt &operator=(const RkGpuGftt &) = delete;

    bool detect(const cv::Mat &image,
                const cv::Mat &mask,
                int max_corners,
                double quality_level,
                double min_distance,
                std::vector<cv::Point2f> &points,
                RkGpuGfttTiming &timing,
                std::string &error);

    std::string renderer() const;
    void shutdown();

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
