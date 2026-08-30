#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/imgproc.hpp>
#include <ros/ros.h>
#include <sensor_msgs/Image.h>

#include "rkgpu_gftt.h"

namespace
{
class Benchmark
{
public:
    explicit Benchmark(ros::NodeHandle &node) : node_(node)
    {
        node_.param<std::string>("topic", topic_, "/camera/infra1/image_rect_raw");
        node_.param<int>("frames", target_frames_, 1000);
        node_.param<int>("max_cnt", max_cnt_, 150);
        node_.param<double>("min_dist", min_dist_, 30.0);
        if (topic_.empty() || target_frames_ <= 0 || max_cnt_ <= 0 ||
            !std::isfinite(min_dist_) || min_dist_ < 0.0 ||
            min_dist_ > static_cast<double>(std::numeric_limits<int>::max()))
        {
            ROS_FATAL("Invalid benchmark parameters: topic must be non-empty, frames/max_cnt"
                      " must be positive, and min_dist must be finite and non-negative");
            exit_code_ = 2;
            ros::shutdown();
            return;
        }
        subscriber_ = node_.subscribe(topic_, 2, &Benchmark::callback, this,
                                     ros::TransportHints().tcpNoDelay());
    }

private:
    static double percentile(std::vector<double> values, double fraction)
    {
        if (values.empty())
            return 0.0;
        std::sort(values.begin(), values.end());
        const size_t index = std::min(values.size() - 1,
                                      static_cast<size_t>(fraction * values.size()));
        return values[index];
    }

    static double repeatability(const std::vector<cv::Point2f> &reference,
                                const std::vector<cv::Point2f> &candidate)
    {
        if (reference.empty())
            return candidate.empty() ? 1.0 : 0.0;
        size_t repeated = 0;
        for (size_t i = 0; i < reference.size(); ++i)
        {
            bool found = false;
            for (size_t j = 0; j < candidate.size(); ++j)
            {
                const double dx = reference[i].x - candidate[j].x;
                const double dy = reference[i].y - candidate[j].y;
                if (dx * dx + dy * dy <= 1.0)
                {
                    found = true;
                    break;
                }
            }
            if (found)
                ++repeated;
        }
        return static_cast<double>(repeated) / reference.size();
    }

    static bool validPointSet(const std::vector<cv::Point2f> &points,
                              const cv::Mat &mask,
                              double min_distance,
                              std::string &error)
    {
        const double minimum_squared = min_distance * min_distance;
        for (size_t i = 0; i < points.size(); ++i)
        {
            const cv::Point2f &point = points[i];
            if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
                point.x < 0.0f || point.y < 0.0f ||
                point.x >= mask.cols || point.y >= mask.rows ||
                mask.at<unsigned char>(static_cast<int>(point.y),
                                       static_cast<int>(point.x)) == 0)
            {
                error = "non-finite, out-of-bounds or masked point";
                return false;
            }
            for (size_t j = 0; j < i; ++j)
            {
                const double dx = point.x - points[j].x;
                const double dy = point.y - points[j].y;
                if (dx * dx + dy * dy < minimum_squared)
                {
                    error = "minimum-distance constraint violated";
                    return false;
                }
            }
        }
        return true;
    }

    void callback(const sensor_msgs::ImageConstPtr &message)
    {
        cv_bridge::CvImageConstPtr bridge;
        try
        {
            bridge = cv_bridge::toCvShare(message, "mono8");
        }
        catch (const cv_bridge::Exception &exception)
        {
            ROS_ERROR_STREAM("cv_bridge failed: " << exception.what());
            return;
        }
        cv::Mat image = bridge->image;
        if (!image.isContinuous())
            image = image.clone();
        const cv::Mat mask(image.size(), CV_8UC1, cv::Scalar(255));

        std::vector<cv::Point2f> cpu_points;
        const std::chrono::steady_clock::time_point cpu_start = std::chrono::steady_clock::now();
        cv::goodFeaturesToTrack(image, cpu_points, max_cnt_, 0.01, min_dist_, mask);
        const std::chrono::steady_clock::time_point cpu_end = std::chrono::steady_clock::now();

        std::vector<cv::Point2f> gpu_points;
        RkGpuGfttTiming gpu_timing;
        std::string error;
        if (!gpu_.detect(image, mask, max_cnt_, 0.01, min_dist_,
                         gpu_points, gpu_timing, error))
        {
            ROS_FATAL_STREAM("RK GPU benchmark failed: " << error);
            ros::shutdown();
            exit_code_ = 2;
            return;
        }
        if (!validPointSet(cpu_points, mask, min_dist_, error) ||
            !validPointSet(gpu_points, mask, min_dist_, error))
        {
            ROS_FATAL_STREAM("GFTT point-set validation failed: " << error);
            ros::shutdown();
            exit_code_ = 3;
            return;
        }

        cpu_ms_.push_back(std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count());
        gpu_ms_.push_back(gpu_timing.total_ms);
        repeatability_.push_back(repeatability(cpu_points, gpu_points));
        point_difference_.push_back(std::abs(static_cast<int>(cpu_points.size()) -
                                             static_cast<int>(gpu_points.size())));

        if (static_cast<int>(cpu_ms_.size()) >= target_frames_)
        {
            const double cpu_p50 = percentile(cpu_ms_, 0.50);
            const double gpu_p50 = percentile(gpu_ms_, 0.50);
            const double gpu_p95 = percentile(gpu_ms_, 0.95);
            const double repeat_p05 = percentile(repeatability_, 0.05);
            const int max_point_difference = *std::max_element(point_difference_.begin(), point_difference_.end());
            std::cout << "RKGPU_BENCHMARK_RESULT {\"frames\":" << cpu_ms_.size()
                      << ",\"renderer\":\"" << gpu_.renderer()
                      << "\",\"cpu_p50_ms\":" << cpu_p50
                      << ",\"gpu_p50_ms\":" << gpu_p50
                      << ",\"gpu_p95_ms\":" << gpu_p95
                      << ",\"speedup_fraction\":" << (cpu_p50 > 0.0 ? 1.0 - gpu_p50 / cpu_p50 : 0.0)
                      << ",\"repeatability_p05\":" << repeat_p05
                      << ",\"max_point_difference\":" << max_point_difference
                      << "}" << std::endl;
            ros::shutdown();
        }
    }

public:
    int exitCode() const { return exit_code_; }

private:
    ros::NodeHandle node_;
    ros::Subscriber subscriber_;
    std::string topic_;
    int target_frames_ = 1000;
    int max_cnt_ = 150;
    double min_dist_ = 30.0;
    int exit_code_ = 0;
    RkGpuGftt gpu_;
    std::vector<double> cpu_ms_;
    std::vector<double> gpu_ms_;
    std::vector<double> repeatability_;
    std::vector<int> point_difference_;
};
}

int main(int argc, char **argv)
{
    ros::init(argc, argv, "rkgpu_gftt_benchmark");
    ros::NodeHandle node("~");
    Benchmark benchmark(node);
    ros::spin();
    return benchmark.exitCode();
}
