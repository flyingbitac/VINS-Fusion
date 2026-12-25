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

#include <stdio.h>
#include <cassert>
#include <queue>
#include <map>
#include <thread>
#include <mutex>
#include <cstdint>
#include <atomic>
#include <memory>
#include <string>
#include <vector>
#include <rclcpp/rclcpp.hpp>
#include <cv_bridge/cv_bridge.hpp>
#include <opencv2/opencv.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/header.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include "estimator/estimator.h"
#include "estimator/parameters.h"
#include "utility/visualization.h"
#include "utility/ros_compat.h"

Estimator estimator;

queue<sensor_msgs::msg::Imu::ConstSharedPtr> imu_buf;
queue<sensor_msgs::msg::PointCloud::ConstSharedPtr> feature_buf;
queue<sensor_msgs::msg::Image::ConstSharedPtr> img0_buf;
queue<sensor_msgs::msg::Image::ConstSharedPtr> img1_buf;
std::mutex m_buf;
size_t image_queue_limit = 30;
uint64_t img0_drop_count = 0;
uint64_t img1_drop_count = 0;
std::atomic<bool> sync_running(true);

void trim_image_queue(queue<sensor_msgs::msg::Image::ConstSharedPtr> &buffer,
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
        RCLCPP_WARN_STREAM_THROTTLE(vinsLogger(), vinsClock(), 5000,
                                    "VINS image backlog: dropped " << drop_count
                                    << " old " << camera_name << " frames (queue limit "
                                    << image_queue_limit << ")");
    }
}


void img0_callback(const sensor_msgs::msg::Image::ConstSharedPtr img_msg)
{
    std::lock_guard<std::mutex> lock(m_buf);
    img0_buf.push(img_msg);
    trim_image_queue(img0_buf, img0_drop_count, "camera 0");
}

void img1_callback(const sensor_msgs::msg::Image::ConstSharedPtr img_msg)
{
    std::lock_guard<std::mutex> lock(m_buf);
    img1_buf.push(img_msg);
    trim_image_queue(img1_buf, img1_drop_count, "camera 1");
}


cv::Mat getImageFromMsg(const sensor_msgs::msg::Image::ConstSharedPtr &img_msg)
{
    cv_bridge::CvImageConstPtr ptr;
    if (img_msg->encoding == "8UC1")
    {
        sensor_msgs::msg::Image img;
        img.header = img_msg->header;
        img.height = img_msg->height;
        img.width = img_msg->width;
        img.is_bigendian = img_msg->is_bigendian;
        img.step = img_msg->step;
        img.data = img_msg->data;
        img.encoding = "mono8";
        ptr = cv_bridge::toCvCopy(img, sensor_msgs::image_encodings::MONO8);
    }
    else
        ptr = cv_bridge::toCvCopy(img_msg, sensor_msgs::image_encodings::MONO8);

    cv::Mat img = ptr->image.clone();
    return img;
}

// extract images with same timestamp from two topics
void sync_process()
{
    while (sync_running.load())
    {
        if (STEREO)
        {
            cv::Mat image0, image1;
            std_msgs::msg::Header header;
            double time = 0;
            m_buf.lock();
            if (!img0_buf.empty() && !img1_buf.empty())
            {
                double time0 = fromRosTime(img0_buf.front()->header.stamp);
                double time1 = fromRosTime(img1_buf.front()->header.stamp);
                // 0.003s sync tolerance
                if (time0 < time1 - 0.003)
                {
                    img0_buf.pop();
                    printf("throw img0\n");
                }
                else if (time0 > time1 + 0.003)
                {
                    img1_buf.pop();
                    printf("throw img1\n");
                }
                else
                {
                    time = fromRosTime(img0_buf.front()->header.stamp);
                    header = img0_buf.front()->header;
                    image0 = getImageFromMsg(img0_buf.front());
                    img0_buf.pop();
                    image1 = getImageFromMsg(img1_buf.front());
                    img1_buf.pop();
                }
            }
            m_buf.unlock();
            if (!image0.empty())
                estimator.inputImage(time, image0, image1);
        }
        else
        {
            cv::Mat image;
            std_msgs::msg::Header header;
            double time = 0;
            m_buf.lock();
            if (!img0_buf.empty())
            {
                time = fromRosTime(img0_buf.front()->header.stamp);
                header = img0_buf.front()->header;
                image = getImageFromMsg(img0_buf.front());
                img0_buf.pop();
            }
            m_buf.unlock();
            if (!image.empty())
                estimator.inputImage(time, image);
        }

        std::chrono::milliseconds dura(2);
        std::this_thread::sleep_for(dura);
    }
    estimator.shutdownFrontend();
}


void imu_callback(const sensor_msgs::msg::Imu::ConstSharedPtr imu_msg)
{
    double t = fromRosTime(imu_msg->header.stamp);
    double dx = imu_msg->linear_acceleration.x;
    double dy = imu_msg->linear_acceleration.y;
    double dz = imu_msg->linear_acceleration.z;
    double rx = imu_msg->angular_velocity.x;
    double ry = imu_msg->angular_velocity.y;
    double rz = imu_msg->angular_velocity.z;
    Vector3d acc(dx, dy, dz);
    Vector3d gyr(rx, ry, rz);
    estimator.inputIMU(t, acc, gyr);
    return;
}


void feature_callback(const sensor_msgs::msg::PointCloud::ConstSharedPtr feature_msg)
{
    map<int, vector<pair<int, Eigen::Matrix<double, 7, 1>>>> featureFrame;
    for (unsigned int i = 0; i < feature_msg->points.size(); i++)
    {
        int feature_id = feature_msg->channels[0].values[i];
        int camera_id = feature_msg->channels[1].values[i];
        double x = feature_msg->points[i].x;
        double y = feature_msg->points[i].y;
        double z = feature_msg->points[i].z;
        double p_u = feature_msg->channels[2].values[i];
        double p_v = feature_msg->channels[3].values[i];
        double velocity_x = feature_msg->channels[4].values[i];
        double velocity_y = feature_msg->channels[5].values[i];
        if (feature_msg->channels.size() > 5)
        {
            double gx = feature_msg->channels[6].values[i];
            double gy = feature_msg->channels[7].values[i];
            double gz = feature_msg->channels[8].values[i];
            pts_gt[feature_id] = Eigen::Vector3d(gx, gy, gz);
        }
        assert(z == 1);
        Eigen::Matrix<double, 7, 1> xyz_uv_velocity;
        xyz_uv_velocity << x, y, z, p_u, p_v, velocity_x, velocity_y;
        featureFrame[feature_id].emplace_back(camera_id, xyz_uv_velocity);
    }
    double t = fromRosTime(feature_msg->header.stamp);
    estimator.inputFeature(t, featureFrame);
    return;
}

void restart_callback(const std_msgs::msg::Bool::ConstSharedPtr restart_msg)
{
    if (restart_msg->data == true)
    {
        RCLCPP_WARN(vinsLogger(), "restart the estimator!");
        estimator.clearState();
        estimator.setParameter();
    }
    return;
}

void imu_switch_callback(const std_msgs::msg::Bool::ConstSharedPtr switch_msg)
{
    if (switch_msg->data == true)
    {
        estimator.changeSensorType(1, STEREO);
    }
    else
    {
        estimator.changeSensorType(0, STEREO);
    }
    return;
}

void cam_switch_callback(const std_msgs::msg::Bool::ConstSharedPtr switch_msg)
{
    if (switch_msg->data == true)
    {
        estimator.changeSensorType(USE_IMU, 1);
    }
    else
    {
        estimator.changeSensorType(USE_IMU, 0);
    }
    return;
}

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    auto non_ros_args = rclcpp::remove_ros_arguments(argc, argv);
    auto node = std::make_shared<rclcpp::Node>("vins_fusion");

    std::string config_file;
    if (non_ros_args.size() >= 2)
    {
        config_file = non_ros_args[1];
    }
    else
    {
        config_file = node->declare_parameter<std::string>("config_file", "");
    }

    if (config_file.empty())
    {
        printf("please input: ros2 run vins vins_node [config file] \n"
               "for example: ros2 run vins vins_node "
               "/path/to/VINS-Fusion/config/fast_drone_250.yaml \n");
        rclcpp::shutdown();
        return 1;
    }

    printf("config_file: %s\n", config_file.c_str());

    readParameters(config_file, node);
    int configured_image_queue_limit = node->declare_parameter<int>(
        "image_queue_limit", static_cast<int>(image_queue_limit));
    if (configured_image_queue_limit < 1)
    {
        RCLCPP_WARN(vinsLogger(), "image_queue_limit must be positive; using 1");
        configured_image_queue_limit = 1;
    }
    image_queue_limit = static_cast<size_t>(configured_image_queue_limit);
    estimator.setParameter();

#ifdef EIGEN_DONT_PARALLELIZE
    RCLCPP_DEBUG(vinsLogger(), "EIGEN_DONT_PARALLELIZE");
#endif

    RCLCPP_WARN(vinsLogger(), "waiting for image and imu...");

    registerPub(node);

    const auto imu_qos = rclcpp::SensorDataQoS().keep_last(2000);
    const auto img_qos = rclcpp::SensorDataQoS().keep_last(100);

    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_imu;
    if (USE_IMU)
    {
        sub_imu = node->create_subscription<sensor_msgs::msg::Imu>(IMU_TOPIC, imu_qos, imu_callback);
    }
    auto sub_feature = node->create_subscription<sensor_msgs::msg::PointCloud>(
        "/feature_tracker/feature", rclcpp::QoS(2000), feature_callback);
    auto sub_img0 = node->create_subscription<sensor_msgs::msg::Image>(
        IMAGE0_TOPIC, img_qos, img0_callback);
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_img1;
    if (STEREO)
    {
        sub_img1 = node->create_subscription<sensor_msgs::msg::Image>(
            IMAGE1_TOPIC, img_qos, img1_callback);
    }
    auto sub_restart = node->create_subscription<std_msgs::msg::Bool>(
        "/vins_restart", rclcpp::QoS(100), restart_callback);
    auto sub_imu_switch = node->create_subscription<std_msgs::msg::Bool>(
        "/vins_imu_switch", rclcpp::QoS(100), imu_switch_callback);
    auto sub_cam_switch = node->create_subscription<std_msgs::msg::Bool>(
        "/vins_cam_switch", rclcpp::QoS(100), cam_switch_callback);

    std::thread sync_thread{sync_process};
    rclcpp::spin(node);
    sync_running.store(false);
    sync_thread.join();
    estimator.stopProcessThread();
    unregisterPub();
    rclcpp::shutdown();

    return 0;
}
