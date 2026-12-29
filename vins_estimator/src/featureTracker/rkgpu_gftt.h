#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

struct RkGpuGfttTiming
{
    double upload_ms = 0.0;
    double dispatch_ms = 0.0;
    double readback_ms = 0.0;
    double response_ms = 0.0;
    double selection_ms = 0.0;
    double total_ms = 0.0;
    int gpu_candidates = 0;
};

class RkGpuGftt
{
public:
    RkGpuGftt();
    ~RkGpuGftt();

    RkGpuGftt(const RkGpuGftt &) = delete;
    RkGpuGftt &operator=(const RkGpuGftt &) = delete;

    // Backwards-compatible synchronous GFTT interface (supports arbitrary CV_8UC1 mask or empty mask).
    bool detect(const cv::Mat &image,
                const cv::Mat &mask,
                int max_corners,
                double quality_level,
                double min_distance,
                std::vector<cv::Point2f> &points,
                RkGpuGfttTiming &timing,
                std::string &error);

    // Zero-mask-allocation synchronous overload for L1/L2 grid-based feature tracking.
    bool detectWithExistingPoints(const cv::Mat &image,
                                  const std::vector<cv::Point2f> &existing_pts,
                                  const cv::Mat &optional_mask,
                                  int max_corners,
                                  double quality_level,
                                  double min_distance,
                                  std::vector<cv::Point2f> &points,
                                  RkGpuGfttTiming &timing,
                                  std::string &error);

    // Async pipelined API for CPU/GPU overlap:
    // 1. Call submitAsync(cur_img, quality_level, err) at the start of trackImage() (~0.4 ms CPU, non-blocking glFlush).
    // 2. Run CPU buildOpticalFlowPyramid + Temporal PyrLK while Mali-G52 computes GFTT in parallel.
    // 3. Call finishAsync(...) to read back ~20 KB sparse candidates & select corners (~1.6 ms wait+select),
    //    or discardAsync() if no new corners are needed this frame.
    bool submitAsync(const cv::Mat &image,
                     double quality_level,
                     std::string &error);

    bool finishAsync(const std::vector<cv::Point2f> *existing_pts,
                     const cv::Mat &optional_mask,
                     int max_corners,
                     double quality_level,
                     double min_distance,
                     std::vector<cv::Point2f> &points,
                     RkGpuGfttTiming &timing,
                     std::string &error);

    void discardAsync();

    std::string renderer() const;
    void shutdown();

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
