/*******************************************************
 * Copyright (C) 2019, Aerial Robotics Group, Hong Kong University of Science and Technology
 * 
 * This file is part of VINS.
 * 
 * Licensed under the GNU General Public License v3.0;
 * you may not use this file except in compliance with the License.
 *******************************************************/

#include "visualization.h"

#include <chrono>

using namespace Eigen;

rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pub_odometry;
rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pub_latest_odometry;
rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pub_path;
rclcpp::Publisher<sensor_msgs::msg::PointCloud>::SharedPtr pub_point_cloud;
rclcpp::Publisher<sensor_msgs::msg::PointCloud>::SharedPtr pub_margin_cloud;
rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr pub_key_poses;
rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pub_camera_pose;
rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr pub_camera_pose_visual;
nav_msgs::msg::Path path;

rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pub_keyframe_pose;
rclcpp::Publisher<sensor_msgs::msg::PointCloud>::SharedPtr pub_keyframe_point;
rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pub_extrinsic;
rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_image_track;

static std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster;

CameraPoseVisualization cameraposevisual(1, 0, 0, 1);
static double sum_of_path = 0;
static Vector3d last_path(0.0, 0.0, 0.0);

void registerPub(const rclcpp::Node::SharedPtr &node)
{
    pub_latest_odometry = node->create_publisher<nav_msgs::msg::Odometry>("~/imu_propagate", 1000);
    pub_path = node->create_publisher<nav_msgs::msg::Path>("~/path", 100);
    pub_odometry = node->create_publisher<nav_msgs::msg::Odometry>("~/odometry", 1000);
    pub_point_cloud = node->create_publisher<sensor_msgs::msg::PointCloud>("~/point_cloud", 100);
    pub_margin_cloud = node->create_publisher<sensor_msgs::msg::PointCloud>("~/margin_cloud", 100);
    pub_key_poses = node->create_publisher<visualization_msgs::msg::Marker>("~/key_poses", 100);
    pub_camera_pose = node->create_publisher<nav_msgs::msg::Odometry>("~/camera_pose", 100);
    pub_camera_pose_visual = node->create_publisher<visualization_msgs::msg::MarkerArray>("~/camera_pose_visual", 100);
    pub_keyframe_pose = node->create_publisher<nav_msgs::msg::Odometry>("~/keyframe_pose", 100);
    pub_keyframe_point = node->create_publisher<sensor_msgs::msg::PointCloud>("~/keyframe_point", 100);
    pub_extrinsic = node->create_publisher<nav_msgs::msg::Odometry>("~/extrinsic", 100);
    pub_image_track = node->create_publisher<sensor_msgs::msg::Image>("~/image_track", 100);

    tf_broadcaster = std::make_unique<tf2_ros::TransformBroadcaster>(node);

    cameraposevisual.setScale(0.1);
    cameraposevisual.setLineWidth(0.01);
}

void pubLatestOdometry(const Eigen::Vector3d &P, const Eigen::Quaterniond &Q, const Eigen::Vector3d &V, double t)
{
    if (!pub_latest_odometry)
        return;
    nav_msgs::msg::Odometry odometry;
    odometry.header.stamp = stampFromSec(t);
    odometry.header.frame_id = "world";
    odometry.pose.pose.position.x = P.x();
    odometry.pose.pose.position.y = P.y();
    odometry.pose.pose.position.z = P.z();
    odometry.pose.pose.orientation.x = Q.x();
    odometry.pose.pose.orientation.y = Q.y();
    odometry.pose.pose.orientation.z = Q.z();
    odometry.pose.pose.orientation.w = Q.w();
    odometry.twist.twist.linear.x = V.x();
    odometry.twist.twist.linear.y = V.y();
    odometry.twist.twist.linear.z = V.z();
    pub_latest_odometry->publish(odometry);
}

void pubTrackImage(const cv::Mat &imgTrack, const double t)
{
    if (!pub_image_track || pub_image_track->get_subscription_count() == 0)
        return;
    std_msgs::msg::Header header;
    header.frame_id = "world";
    header.stamp = stampFromSec(t);
    auto imgTrackMsg = cv_bridge::CvImage(header, "bgr8", imgTrack).toImageMsg();
    pub_image_track->publish(*imgTrackMsg);
}

void printStatistics(const Estimator &estimator, double t)
{
    if (estimator.solver_flag != Estimator::SolverFlag::NON_LINEAR)
        return;
    ROS_INFO_STREAM_THROTTLE(0.5,
                             "pose p(m): " << estimator.Ps[WINDOW_SIZE].transpose()
                             << " rpy(deg): " << Utility::R2ypr(estimator.Rs[WINDOW_SIZE]).transpose());
    if (ESTIMATE_EXTRINSIC)
    {
        ROS_INFO_STREAM_THROTTLE(2.0, "extrinsic cam0 tic(m): " << estimator.tic[0].transpose()
                                 << " ric-ypr(deg): " << Utility::R2ypr(estimator.ric[0]).transpose());
        if (NUM_OF_CAM == 2)
            ROS_INFO_STREAM_THROTTLE(2.0, "extrinsic cam1 tic(m): " << estimator.tic[1].transpose()
                                     << " ric-ypr(deg): " << Utility::R2ypr(estimator.ric[1]).transpose());
        static auto last_ex_write = std::chrono::steady_clock::time_point::min();
        const auto now_tp = std::chrono::steady_clock::now();
        if (last_ex_write == std::chrono::steady_clock::time_point::min() ||
            std::chrono::duration<double>(now_tp - last_ex_write).count() >= 2.0)
        {
            last_ex_write = now_tp;
            cv::FileStorage fs(EX_CALIB_RESULT_PATH, cv::FileStorage::WRITE);
            if (fs.isOpened())
            {
                for (int i = 0; i < NUM_OF_CAM; i++)
                {
                    Eigen::Matrix4d eigen_T = Eigen::Matrix4d::Identity();
                    eigen_T.block<3, 3>(0, 0) = estimator.ric[i];
                    eigen_T.block<3, 1>(0, 3) = estimator.tic[i];
                    cv::Mat cv_T;
                    cv::eigen2cv(eigen_T, cv_T);
                    if (i == 0)
                        fs << "body_T_cam0" << cv_T;
                    else
                        fs << "body_T_cam1" << cv_T;
                }
                fs.release();
            }
        }
    }

    static double sum_of_time = 0;
    static int sum_of_calculation = 0;
    sum_of_time += t;
    sum_of_calculation++;
    ROS_DEBUG("vo solver costs: %f ms", t);
    ROS_DEBUG("average of time %f ms", sum_of_time / sum_of_calculation);

    sum_of_path += (estimator.Ps[WINDOW_SIZE] - last_path).norm();
    last_path = estimator.Ps[WINDOW_SIZE];
    ROS_DEBUG("sum of path %f", sum_of_path);
    if (ESTIMATE_TD)
        ROS_INFO_STREAM_THROTTLE(2.0, "td(s): " << estimator.td);
}

void pubOdometry(const Estimator &estimator, const std_msgs::msg::Header &header)
{
    static ofstream fout_traj;
    static ofstream fout_bias;
    static bool files_initialized = false;

    if (estimator.solver_flag == Estimator::SolverFlag::INITIAL)
    {
        if (fout_traj.is_open()) fout_traj.close();
        if (fout_bias.is_open()) fout_bias.close();
        files_initialized = false;

        fout_traj.open(VINS_RESULT_PATH, ios::out);
        if (fout_traj.is_open())
        {
            fout_traj << "#timestamp" << " "
                      << "px" << " "
                      << "py" << " "
                      << "pz" << " "
                      << "qx" << " "
                      << "qy" << " "
                      << "qz" << " "
                      << "qw" << "\n";
        }

        std::string VINS_RESULT_BIAS_PATH = OUTPUT_FOLDER + "/bias.txt";
        fout_bias.open(VINS_RESULT_BIAS_PATH, ios::out);
        if (fout_bias.is_open())
        {
            fout_bias << "timestamp" << " "
                      << "ba_x" << " "
                      << "ba_y" << " "
                      << "ba_z" << " "
                      << "bg_x" << " "
                      << "bg_y" << " "
                      << "bg_z" << "\n";
        }
        files_initialized = true;
    }

    if (estimator.solver_flag == Estimator::SolverFlag::NON_LINEAR)
    {
        nav_msgs::msg::Odometry odometry;
        odometry.header = header;
        odometry.header.frame_id = "world";
        odometry.child_frame_id = "world";
        Quaterniond tmp_Q(estimator.Rs[WINDOW_SIZE]);
        odometry.pose.pose.position.x = estimator.Ps[WINDOW_SIZE].x();
        odometry.pose.pose.position.y = estimator.Ps[WINDOW_SIZE].y();
        odometry.pose.pose.position.z = estimator.Ps[WINDOW_SIZE].z();
        odometry.pose.pose.orientation.x = tmp_Q.x();
        odometry.pose.pose.orientation.y = tmp_Q.y();
        odometry.pose.pose.orientation.z = tmp_Q.z();
        odometry.pose.pose.orientation.w = tmp_Q.w();
        odometry.twist.twist.linear.x = estimator.Vs[WINDOW_SIZE].x();
        odometry.twist.twist.linear.y = estimator.Vs[WINDOW_SIZE].y();
        odometry.twist.twist.linear.z = estimator.Vs[WINDOW_SIZE].z();
        if (pub_odometry)
            pub_odometry->publish(odometry);

        if (pub_path && pub_path->get_subscription_count() > 0)
        {
            geometry_msgs::msg::PoseStamped pose_stamped;
            pose_stamped.header = header;
            pose_stamped.header.frame_id = "world";
            pose_stamped.pose = odometry.pose.pose;
            path.header = header;
            path.header.frame_id = "world";
            path.poses.push_back(pose_stamped);
            pub_path->publish(path);
        }

        if (!files_initialized)
        {
            fout_traj.open(VINS_RESULT_PATH, ios::app);
            fout_bias.open(OUTPUT_FOLDER + "/bias.txt", ios::app);
            files_initialized = true;
        }

        const double stamp_sec = secFromStamp(header.stamp);
        if (fout_traj.is_open())
        {
            fout_traj.setf(ios::fixed, ios::floatfield);
            fout_traj.precision(6);
            fout_traj << stamp_sec << " ";
            fout_traj.precision(8);
            fout_traj << estimator.Ps[WINDOW_SIZE].x() << " "
                      << estimator.Ps[WINDOW_SIZE].y() << " "
                      << estimator.Ps[WINDOW_SIZE].z() << " "
                      << tmp_Q.x() << " "
                      << tmp_Q.y() << " "
                      << tmp_Q.z() << " "
                      << tmp_Q.w() << "\n";
        }

        if (fout_bias.is_open())
        {
            fout_bias.setf(ios::fixed, ios::floatfield);
            fout_bias.precision(6);
            fout_bias << stamp_sec << " ";
            fout_bias.precision(8);
            fout_bias << estimator.Bas[WINDOW_SIZE].x() << " "
                      << estimator.Bas[WINDOW_SIZE].y() << " "
                      << estimator.Bas[WINDOW_SIZE].z() << " "
                      << estimator.Bgs[WINDOW_SIZE].x() << " "
                      << estimator.Bgs[WINDOW_SIZE].y() << " "
                      << estimator.Bgs[WINDOW_SIZE].z() << "\n";
        }
    }
}

void pubKeyPoses(const Estimator &estimator, const std_msgs::msg::Header &header)
{
    if (estimator.key_poses.empty() || !pub_key_poses || pub_key_poses->get_subscription_count() == 0)
        return;
    visualization_msgs::msg::Marker key_poses;
    key_poses.header = header;
    key_poses.header.frame_id = "world";
    key_poses.ns = "key_poses";
    key_poses.type = visualization_msgs::msg::Marker::SPHERE_LIST;
    key_poses.action = visualization_msgs::msg::Marker::ADD;
    key_poses.pose.orientation.w = 1.0;

    key_poses.id = 0;
    key_poses.scale.x = 0.05;
    key_poses.scale.y = 0.05;
    key_poses.scale.z = 0.05;
    key_poses.color.r = 1.0f;
    key_poses.color.a = 1.0f;

    for (int i = 0; i <= WINDOW_SIZE; i++)
    {
        geometry_msgs::msg::Point pose_marker;
        const Vector3d &correct_pose = estimator.key_poses[i];
        pose_marker.x = correct_pose.x();
        pose_marker.y = correct_pose.y();
        pose_marker.z = correct_pose.z();
        key_poses.points.push_back(pose_marker);
    }
    pub_key_poses->publish(key_poses);
}

void pubCameraPose(const Estimator &estimator, const std_msgs::msg::Header &header)
{
    int idx2 = WINDOW_SIZE - 1;

    if (estimator.solver_flag == Estimator::SolverFlag::NON_LINEAR)
    {
        int i = idx2;
        Vector3d P = estimator.Ps[i] + estimator.Rs[i] * estimator.tic[0];
        Quaterniond R(estimator.Rs[i] * estimator.ric[0]);

        nav_msgs::msg::Odometry odometry;
        odometry.header = header;
        odometry.header.frame_id = "world";
        odometry.pose.pose.position.x = P.x();
        odometry.pose.pose.position.y = P.y();
        odometry.pose.pose.position.z = P.z();
        odometry.pose.pose.orientation.x = R.x();
        odometry.pose.pose.orientation.y = R.y();
        odometry.pose.pose.orientation.z = R.z();
        odometry.pose.pose.orientation.w = R.w();

        if (pub_camera_pose && pub_camera_pose->get_subscription_count() > 0)
            pub_camera_pose->publish(odometry);

        if (pub_camera_pose_visual && pub_camera_pose_visual->get_subscription_count() > 0)
        {
            cameraposevisual.reset();
            cameraposevisual.add_pose(P, R);
            if (STEREO)
            {
                Vector3d P_r = estimator.Ps[i] + estimator.Rs[i] * estimator.tic[1];
                Quaterniond R_r(estimator.Rs[i] * estimator.ric[1]);
                cameraposevisual.add_pose(P_r, R_r);
            }
            cameraposevisual.publish_by(pub_camera_pose_visual, odometry.header);
        }
    }
}

void pubPointCloud(const Estimator &estimator, const std_msgs::msg::Header &header)
{
    if (pub_point_cloud && pub_point_cloud->get_subscription_count() > 0)
    {
        sensor_msgs::msg::PointCloud point_cloud;
        point_cloud.header = header;

        for (auto &it_per_id : estimator.f_manager.feature)
        {
            int used_num = static_cast<int>(it_per_id.feature_per_frame.size());
            if (!(used_num >= 2 && it_per_id.start_frame < WINDOW_SIZE - 2))
                continue;
            if (it_per_id.start_frame > WINDOW_SIZE * 3.0 / 4.0 || it_per_id.solve_flag != 1)
                continue;
            int imu_i = it_per_id.start_frame;
            Vector3d pts_i = it_per_id.feature_per_frame[0].point * it_per_id.estimated_depth;
            Vector3d w_pts_i = estimator.Rs[imu_i] * (estimator.ric[0] * pts_i + estimator.tic[0]) + estimator.Ps[imu_i];

            geometry_msgs::msg::Point32 p;
            p.x = static_cast<float>(w_pts_i(0));
            p.y = static_cast<float>(w_pts_i(1));
            p.z = static_cast<float>(w_pts_i(2));
            point_cloud.points.push_back(p);
        }
        pub_point_cloud->publish(point_cloud);
    }

    if (pub_margin_cloud && pub_margin_cloud->get_subscription_count() > 0)
    {
        sensor_msgs::msg::PointCloud margin_cloud;
        margin_cloud.header = header;

        for (auto &it_per_id : estimator.f_manager.feature)
        {
            int used_num = static_cast<int>(it_per_id.feature_per_frame.size());
            if (!(used_num >= 2 && it_per_id.start_frame < WINDOW_SIZE - 2))
                continue;

            if (it_per_id.start_frame == 0 && it_per_id.feature_per_frame.size() <= 2 && it_per_id.solve_flag == 1)
            {
                int imu_i = it_per_id.start_frame;
                Vector3d pts_i = it_per_id.feature_per_frame[0].point * it_per_id.estimated_depth;
                Vector3d w_pts_i = estimator.Rs[imu_i] * (estimator.ric[0] * pts_i + estimator.tic[0]) + estimator.Ps[imu_i];

                geometry_msgs::msg::Point32 p;
                p.x = static_cast<float>(w_pts_i(0));
                p.y = static_cast<float>(w_pts_i(1));
                p.z = static_cast<float>(w_pts_i(2));
                margin_cloud.points.push_back(p);
            }
        }
        pub_margin_cloud->publish(margin_cloud);
    }
}

void pubTF(const Estimator &estimator, const std_msgs::msg::Header &header)
{
    if (estimator.solver_flag != Estimator::SolverFlag::NON_LINEAR)
        return;

    if (tf_broadcaster)
    {
        geometry_msgs::msg::TransformStamped t_body;
        t_body.header = header;
        t_body.header.frame_id = "world";
        t_body.child_frame_id = "body";
        const Vector3d &correct_t = estimator.Ps[WINDOW_SIZE];
        const Quaterniond correct_q(estimator.Rs[WINDOW_SIZE]);
        t_body.transform.translation.x = correct_t.x();
        t_body.transform.translation.y = correct_t.y();
        t_body.transform.translation.z = correct_t.z();
        t_body.transform.rotation.x = correct_q.x();
        t_body.transform.rotation.y = correct_q.y();
        t_body.transform.rotation.z = correct_q.z();
        t_body.transform.rotation.w = correct_q.w();
        tf_broadcaster->sendTransform(t_body);

        geometry_msgs::msg::TransformStamped t_cam;
        t_cam.header = header;
        t_cam.header.frame_id = "body";
        t_cam.child_frame_id = "camera";
        const Quaterniond cam_q(estimator.ric[0]);
        t_cam.transform.translation.x = estimator.tic[0].x();
        t_cam.transform.translation.y = estimator.tic[0].y();
        t_cam.transform.translation.z = estimator.tic[0].z();
        t_cam.transform.rotation.x = cam_q.x();
        t_cam.transform.rotation.y = cam_q.y();
        t_cam.transform.rotation.z = cam_q.z();
        t_cam.transform.rotation.w = cam_q.w();
        tf_broadcaster->sendTransform(t_cam);
    }

    if (pub_extrinsic && pub_extrinsic->get_subscription_count() > 0)
    {
        nav_msgs::msg::Odometry odometry;
        odometry.header = header;
        odometry.header.frame_id = "world";
        odometry.pose.pose.position.x = estimator.tic[0].x();
        odometry.pose.pose.position.y = estimator.tic[0].y();
        odometry.pose.pose.position.z = estimator.tic[0].z();
        Quaterniond tmp_q{estimator.ric[0]};
        odometry.pose.pose.orientation.x = tmp_q.x();
        odometry.pose.pose.orientation.y = tmp_q.y();
        odometry.pose.pose.orientation.z = tmp_q.z();
        odometry.pose.pose.orientation.w = tmp_q.w();
        pub_extrinsic->publish(odometry);
    }
}

void pubKeyframe(const Estimator &estimator)
{
    if (estimator.solver_flag == Estimator::SolverFlag::NON_LINEAR && estimator.marginalization_flag == 0)
    {
        int i = WINDOW_SIZE - 2;
        Vector3d P = estimator.Ps[i];
        Quaterniond R(estimator.Rs[i]);

        if (pub_keyframe_pose && pub_keyframe_pose->get_subscription_count() > 0)
        {
            nav_msgs::msg::Odometry odometry;
            odometry.header.stamp = stampFromSec(estimator.Headers[WINDOW_SIZE - 2]);
            odometry.header.frame_id = "world";
            odometry.pose.pose.position.x = P.x();
            odometry.pose.pose.position.y = P.y();
            odometry.pose.pose.position.z = P.z();
            odometry.pose.pose.orientation.x = R.x();
            odometry.pose.pose.orientation.y = R.y();
            odometry.pose.pose.orientation.z = R.z();
            odometry.pose.pose.orientation.w = R.w();
            pub_keyframe_pose->publish(odometry);
        }

        if (!pub_keyframe_point || pub_keyframe_point->get_subscription_count() == 0)
            return;

        sensor_msgs::msg::PointCloud point_cloud;
        point_cloud.header.stamp = stampFromSec(estimator.Headers[WINDOW_SIZE - 2]);
        point_cloud.header.frame_id = "world";
        for (auto &it_per_id : estimator.f_manager.feature)
        {
            int frame_size = static_cast<int>(it_per_id.feature_per_frame.size());
            if (it_per_id.start_frame < WINDOW_SIZE - 2 &&
                it_per_id.start_frame + frame_size - 1 >= WINDOW_SIZE - 2 &&
                it_per_id.solve_flag == 1)
            {
                int imu_i = it_per_id.start_frame;
                Vector3d pts_i = it_per_id.feature_per_frame[0].point * it_per_id.estimated_depth;
                Vector3d w_pts_i = estimator.Rs[imu_i] * (estimator.ric[0] * pts_i + estimator.tic[0]) + estimator.Ps[imu_i];
                geometry_msgs::msg::Point32 p;
                p.x = static_cast<float>(w_pts_i(0));
                p.y = static_cast<float>(w_pts_i(1));
                p.z = static_cast<float>(w_pts_i(2));
                point_cloud.points.push_back(p);

                int imu_j = WINDOW_SIZE - 2 - it_per_id.start_frame;
                sensor_msgs::msg::ChannelFloat32 p_2d;
                p_2d.values.push_back(static_cast<float>(it_per_id.feature_per_frame[imu_j].point.x()));
                p_2d.values.push_back(static_cast<float>(it_per_id.feature_per_frame[imu_j].point.y()));
                p_2d.values.push_back(static_cast<float>(it_per_id.feature_per_frame[imu_j].uv.x()));
                p_2d.values.push_back(static_cast<float>(it_per_id.feature_per_frame[imu_j].uv.y()));
                p_2d.values.push_back(static_cast<float>(it_per_id.feature_id));
                point_cloud.channels.push_back(p_2d);
            }
        }
        pub_keyframe_point->publish(point_cloud);
    }
}
