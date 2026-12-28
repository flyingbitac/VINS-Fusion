/*******************************************************
 * Copyright (C) 2019, Aerial Robotics Group, Hong Kong University of Science and Technology
 * 
 * This file is part of VINS.
 * 
 * Licensed under the GNU General Public License v3.0;
 * you may not use this file except in compliance with the License.
 *
 * Author: Qin Tong (qintonguav@gmail.com)
 *******************************************************/

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <pthread.h>
#include <queue>
#include <string>
#include <thread>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <cv_bridge/cv_bridge.hpp>
#include <opencv2/opencv.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <std_msgs/msg/bool.hpp>

#include "estimator/estimator.h"
#include "estimator/parameters.h"
#include "utility/visualization.h"
#include "utility/vins_profiler.h"

Estimator estimator;

std::queue<sensor_msgs::msg::Image::ConstSharedPtr> img0_buf;
std::queue<sensor_msgs::msg::Image::ConstSharedPtr> img1_buf;
std::mutex m_buf;
std::condition_variable cv_buf;
size_t image_queue_limit = 30;
uint64_t img0_drop_count = 0;
uint64_t img1_drop_count = 0;
std::atomic<bool> sync_running(true);

void trim_image_queue(std::queue<sensor_msgs::msg::Image::ConstSharedPtr> &buffer,
                      uint64_t &drop_count,
                      const char *camera_name)
{
    bool dropped = false;
    while (buffer.size() > image_queue_limit)
    {
        buffer.pop();
        ++drop_count;
        dropped = true;
    }
    if (dropped)
    {
        ROS_WARN_STREAM_THROTTLE(5.0, "VINS image backlog: dropped " << drop_count
                                 << " old " << camera_name << " frames (queue limit "
                                 << image_queue_limit << ")");
    }
}

void img0_callback(const sensor_msgs::msg::Image::ConstSharedPtr img_msg)
{
    {
        std::lock_guard<std::mutex> lock(m_buf);
        img0_buf.push(img_msg);
        trim_image_queue(img0_buf, img0_drop_count, "camera 0");
    }
    cv_buf.notify_one();
}

void img1_callback(const sensor_msgs::msg::Image::ConstSharedPtr img_msg)
{
    {
        std::lock_guard<std::mutex> lock(m_buf);
        img1_buf.push(img_msg);
        trim_image_queue(img1_buf, img1_drop_count, "camera 1");
    }
    cv_buf.notify_one();
}

// Zero-copy view for mono8 / 8UC1 while caller keeps img_msg alive across estimator.inputImage().
cv::Mat getImageViewFromMsg(const sensor_msgs::msg::Image::ConstSharedPtr &img_msg, cv::Mat &owned_fallback)
{
    if ((img_msg->encoding == sensor_msgs::image_encodings::MONO8 ||
         img_msg->encoding == sensor_msgs::image_encodings::TYPE_8UC1) &&
        !img_msg->data.empty() && img_msg->height > 0 && img_msg->width > 0)
    {
        const size_t step = img_msg->step > 0 ? static_cast<size_t>(img_msg->step)
                                              : static_cast<size_t>(img_msg->width);
        return cv::Mat(static_cast<int>(img_msg->height),
                       static_cast<int>(img_msg->width),
                       CV_8UC1,
                       const_cast<uint8_t *>(img_msg->data.data()),
                       step);
    }
    cv_bridge::CvImageConstPtr ptr = cv_bridge::toCvCopy(img_msg, sensor_msgs::image_encodings::MONO8);
    owned_fallback = ptr->image;
    return owned_fallback;
}

void sync_process()
{
    pthread_setname_np(pthread_self(), "vins_sync");
    // Warm up EGL/GLES3 GPU frontend on the SAME thread that executes trackImage()!
    estimator.warmupFrontend();

    while (sync_running.load())
    {
        if (STEREO)
        {
            sensor_msgs::msg::Image::ConstSharedPtr msg0, msg1;
            double time = 0.0;
            {
                std::unique_lock<std::mutex> lock(m_buf);
                cv_buf.wait(lock, []() {
                    return !sync_running.load() || (!img0_buf.empty() && !img1_buf.empty());
                });
                if (!sync_running.load())
                    break;

                while (!img0_buf.empty() && !img1_buf.empty())
                {
                    double time0 = secFromStamp(img0_buf.front()->header.stamp);
                    double time1 = secFromStamp(img1_buf.front()->header.stamp);
                    if (time0 < time1 - 0.003)
                    {
                        img0_buf.pop();
                        std::printf("throw img0\n");
                    }
                    else if (time0 > time1 + 0.003)
                    {
                        img1_buf.pop();
                        std::printf("throw img1\n");
                    }
                    else
                    {
                        time = time0;
                        msg0 = img0_buf.front();
                        img0_buf.pop();
                        msg1 = img1_buf.front();
                        img1_buf.pop();
                        break;
                    }
                }
            }
            if (msg0 && msg1)
            {
                cv::Mat fallback0, fallback1;
                cv::Mat image0 = getImageViewFromMsg(msg0, fallback0);
                cv::Mat image1 = getImageViewFromMsg(msg1, fallback1);
                if (!image0.empty())
                    estimator.inputImage(time, image0, image1);
            }
        }
        else
        {
            sensor_msgs::msg::Image::ConstSharedPtr msg0;
            double time = 0.0;
            {
                std::unique_lock<std::mutex> lock(m_buf);
                cv_buf.wait(lock, []() {
                    return !sync_running.load() || !img0_buf.empty();
                });
                if (!sync_running.load())
                    break;

                if (!img0_buf.empty())
                {
                    time = secFromStamp(img0_buf.front()->header.stamp);
                    msg0 = img0_buf.front();
                    img0_buf.pop();
                }
            }
            if (msg0)
            {
                cv::Mat fallback0;
                cv::Mat image = getImageViewFromMsg(msg0, fallback0);
                if (!image.empty())
                    estimator.inputImage(time, image);
            }
        }
    }
    estimator.shutdownFrontend();
}

void imu_callback(const sensor_msgs::msg::Imu::ConstSharedPtr imu_msg)
{
    const double t = secFromStamp(imu_msg->header.stamp);
    const Eigen::Vector3d acc(imu_msg->linear_acceleration.x,
                              imu_msg->linear_acceleration.y,
                              imu_msg->linear_acceleration.z);
    const Eigen::Vector3d gyr(imu_msg->angular_velocity.x,
                              imu_msg->angular_velocity.y,
                              imu_msg->angular_velocity.z);
    estimator.inputIMU(t, acc, gyr);
}

void feature_callback(const sensor_msgs::msg::PointCloud::ConstSharedPtr feature_msg)
{
    std::map<int, std::vector<std::pair<int, Eigen::Matrix<double, 7, 1>>>> featureFrame;
    for (unsigned int i = 0; i < feature_msg->points.size(); i++)
    {
        int feature_id = static_cast<int>(feature_msg->channels[0].values[i]);
        int camera_id = static_cast<int>(feature_msg->channels[1].values[i]);
        double x = feature_msg->points[i].x;
        double y = feature_msg->points[i].y;
        double z = feature_msg->points[i].z;
        double p_u = feature_msg->channels[2].values[i];
        double p_v = feature_msg->channels[3].values[i];
        double velocity_x = feature_msg->channels[4].values[i];
        double velocity_y = feature_msg->channels[5].values[i];
        if (feature_msg->channels.size() > 8)
        {
            double gx = feature_msg->channels[6].values[i];
            double gy = feature_msg->channels[7].values[i];
            double gz = feature_msg->channels[8].values[i];
            pts_gt[feature_id] = Eigen::Vector3d(gx, gy, gz);
        }
        ROS_ASSERT(z == 1.0);
        Eigen::Matrix<double, 7, 1> xyz_uv_velocity;
        xyz_uv_velocity << x, y, z, p_u, p_v, velocity_x, velocity_y;
        featureFrame[feature_id].emplace_back(camera_id, xyz_uv_velocity);
    }
    const double t = secFromStamp(feature_msg->header.stamp);
    estimator.inputFeature(t, featureFrame);
}

void restart_callback(const std_msgs::msg::Bool::ConstSharedPtr restart_msg)
{
    if (restart_msg->data)
    {
        ROS_WARN("restart the estimator!");
        estimator.clearState();
        estimator.setParameter();
    }
}

void imu_switch_callback(const std_msgs::msg::Bool::ConstSharedPtr switch_msg)
{
    estimator.changeSensorType(switch_msg->data ? 1 : 0, STEREO);
}

void cam_switch_callback(const std_msgs::msg::Bool::ConstSharedPtr switch_msg)
{
    estimator.changeSensorType(USE_IMU, switch_msg->data ? 1 : 0);
}

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    pthread_setname_np(pthread_self(), "vins_ros");

    auto node = std::make_shared<rclcpp::Node>("vins_fusion");

    // Extract optional positional config_file argument cleanly via rclcpp::remove_ros_arguments
    std::string positional_config;
    const auto non_ros_args = rclcpp::remove_ros_arguments(argc, argv);
    if (non_ros_args.size() >= 2)
    {
        positional_config = non_ros_args[1];
    }

    node->declare_parameter<std::string>("config_file", positional_config);
    node->declare_parameter<std::string>("frontend_backend", "auto");
    node->declare_parameter<int>("show_track", 0);
    node->declare_parameter<int>("max_cnt", 150);
    node->declare_parameter<int>("image_width", 640);
    node->declare_parameter<int>("image_height", 480);
    node->declare_parameter<bool>("rkgpu_timing", false);
    node->declare_parameter<bool>("vins_profile", vins_prof::isEnabled());
    node->declare_parameter<int>("image_queue_limit", static_cast<int>(image_queue_limit));
    node->declare_parameter<bool>("qos_best_effort", false);

    std::string config_file = node->get_parameter("config_file").as_string();
    if (config_file.empty())
        config_file = positional_config;

    if (config_file.empty())
    {
        std::printf("please input: ros2 run vins vins_node [config file] or pass -p config_file:=<yaml>\n");
        rclcpp::shutdown();
        return 1;
    }
    std::printf("config_file: %s\n", config_file.c_str());

    const bool vins_profile_param = node->get_parameter("vins_profile").as_bool();
    vins_prof::setEnabled(vins_profile_param);

    if (const char *cv_thr_env = std::getenv("VINS_CV_THREADS"))
    {
        int cv_thr = std::atoi(cv_thr_env);
        if (cv_thr >= 0 && cv_thr <= 8)
        {
            cv::setNumThreads(cv_thr);
            ROS_INFO("OpenCV num_threads set to %d (VINS_CV_THREADS)", cv::getNumThreads());
        }
    }
#if defined(__aarch64__)
    else
    {
        cv::setNumThreads(1);
    }
#endif

    ParameterOverrides overrides;
    overrides.frontend_backend = node->get_parameter("frontend_backend").as_string();
    overrides.show_track = static_cast<int>(node->get_parameter("show_track").as_int());
    overrides.max_cnt = static_cast<int>(node->get_parameter("max_cnt").as_int());
    overrides.image_width = static_cast<int>(node->get_parameter("image_width").as_int());
    overrides.image_height = static_cast<int>(node->get_parameter("image_height").as_int());
    overrides.rkgpu_timing = node->get_parameter("rkgpu_timing").as_bool();

    readParameters(config_file, overrides);

    int configured_image_queue_limit = static_cast<int>(node->get_parameter("image_queue_limit").as_int());
    if (configured_image_queue_limit < 1)
    {
        ROS_WARN("image_queue_limit must be positive; using 1");
        configured_image_queue_limit = 1;
    }
    image_queue_limit = static_cast<size_t>(configured_image_queue_limit);

    estimator.setParameter();

    ROS_WARN("waiting for image and imu...");
    registerPub(node);

    const bool use_best_effort = node->get_parameter("qos_best_effort").as_bool();
    auto imu_qos = rclcpp::QoS(rclcpp::KeepLast(2000));
    auto img_qos = rclcpp::QoS(rclcpp::KeepLast(100));
    if (use_best_effort)
    {
        imu_qos.best_effort();
        img_qos.best_effort();
    }
    else
    {
        imu_qos.reliable();
        img_qos.reliable();
    }

    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_imu;
    if (USE_IMU)
    {
        sub_imu = node->create_subscription<sensor_msgs::msg::Imu>(IMU_TOPIC, imu_qos, imu_callback);
    }
    auto sub_feature = node->create_subscription<sensor_msgs::msg::PointCloud>(
        "/feature_tracker/feature", rclcpp::QoS(rclcpp::KeepLast(2000)).reliable(), feature_callback);
    auto sub_img0 = node->create_subscription<sensor_msgs::msg::Image>(IMAGE0_TOPIC, img_qos, img0_callback);
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_img1;
    if (STEREO)
    {
        sub_img1 = node->create_subscription<sensor_msgs::msg::Image>(IMAGE1_TOPIC, img_qos, img1_callback);
    }
    auto sub_restart = node->create_subscription<std_msgs::msg::Bool>("/vins_restart", 10, restart_callback);
    auto sub_imu_switch = node->create_subscription<std_msgs::msg::Bool>("/vins_imu_switch", 10, imu_switch_callback);
    auto sub_cam_switch = node->create_subscription<std_msgs::msg::Bool>("/vins_cam_switch", 10, cam_switch_callback);

    std::thread sync_thread{sync_process};
    rclcpp::spin(node);

    sync_running.store(false);
    cv_buf.notify_all();
    if (sync_thread.joinable())
        sync_thread.join();

    rclcpp::shutdown();
    return 0;
}
