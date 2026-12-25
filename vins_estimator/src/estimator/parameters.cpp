/*******************************************************
 * Copyright (C) 2019, Aerial Robotics Group, Hong Kong University of Science and Technology
 * 
 * This file is part of VINS.
 * 
 * Licensed under the GNU General Public License v3.0;
 * you may not use this file except in compliance with the License.
 *******************************************************/

#include "parameters.h"

#include <cassert>
#include <cstdlib>

double INIT_DEPTH;
double MIN_PARALLAX;
double ACC_N, ACC_W;
double GYR_N, GYR_W;

std::vector<Eigen::Matrix3d> RIC;
std::vector<Eigen::Vector3d> TIC;

Eigen::Vector3d G{0.0, 0.0, 9.8};

double BIAS_ACC_THRESHOLD;
double BIAS_GYR_THRESHOLD;
double SOLVER_TIME;
int NUM_ITERATIONS;
int ESTIMATE_EXTRINSIC;
int ESTIMATE_TD;
int ROLLING_SHUTTER;
std::string EX_CALIB_RESULT_PATH;
std::string VINS_RESULT_PATH;
std::string OUTPUT_FOLDER;
std::string IMU_TOPIC;
int ROW, COL;
double TD;
int NUM_OF_CAM;
int STEREO;
int USE_IMU;
int MULTIPLE_THREAD;
map<int, Eigen::Vector3d> pts_gt;
std::string IMAGE0_TOPIC, IMAGE1_TOPIC;
std::string FISHEYE_MASK;
std::vector<std::string> CAM_NAMES;
int MAX_CNT;
int MIN_DIST;
double F_THRESHOLD;
int SHOW_TRACK;
int FLOW_BACK;
std::string FRONTEND_BACKEND = "auto";
bool RKGPU_TIMING = false;

namespace
{
template <typename T>
T declareOrGetParam(const rclcpp::Node::SharedPtr &node, const std::string &name, const T &default_value)
{
    if (!node->has_parameter(name))
    {
        return node->declare_parameter<T>(name, default_value);
    }
    T val = default_value;
    node->get_parameter(name, val);
    return val;
}
}  // namespace

void readParameters(std::string config_file, const rclcpp::Node::SharedPtr &node)
{
    FILE *fh = fopen(config_file.c_str(), "r");
    if (fh == NULL)
    {
        RCLCPP_WARN(vinsLogger(), "config_file dosen't exist; wrong config_file path");
        std::abort();
        return;
    }
    fclose(fh);

    cv::FileStorage fsSettings(config_file, cv::FileStorage::READ);
    if (!fsSettings.isOpened())
    {
        std::cerr << "ERROR: Wrong path to settings" << std::endl;
    }

    fsSettings["image0_topic"] >> IMAGE0_TOPIC;
    fsSettings["image1_topic"] >> IMAGE1_TOPIC;

    const int default_max_cnt = fsSettings["max_cnt"].empty() ? 150 : static_cast<int>(fsSettings["max_cnt"]);
    MAX_CNT = declareOrGetParam<int>(node, "max_cnt", default_max_cnt);

    MIN_DIST = fsSettings["min_dist"];
    F_THRESHOLD = fsSettings["F_threshold"];

    const int default_show_track = fsSettings["show_track"].empty() ? 1 : static_cast<int>(fsSettings["show_track"]);
    SHOW_TRACK = declareOrGetParam<int>(node, "show_track", default_show_track);
    FLOW_BACK = fsSettings["flow_back"];

    FRONTEND_BACKEND = declareOrGetParam<std::string>(node, "frontend_backend", "auto");
    RKGPU_TIMING = declareOrGetParam<bool>(node, "rkgpu_timing", false);
    if (FRONTEND_BACKEND != "auto" && FRONTEND_BACKEND != "rkgpu" && FRONTEND_BACKEND != "cpu")
    {
        RCLCPP_WARN_STREAM(vinsLogger(), "Unknown frontend_backend='" << FRONTEND_BACKEND << "'; using cpu");
        FRONTEND_BACKEND = "cpu";
    }
    RCLCPP_INFO_STREAM(vinsLogger(), "Feature detector backend: " << FRONTEND_BACKEND
                       << ", rkgpu_timing=" << (RKGPU_TIMING ? "true" : "false"));

    MULTIPLE_THREAD = fsSettings["multiple_thread"];

    USE_IMU = fsSettings["imu"];
    printf("USE_IMU: %d\n", USE_IMU);
    if (USE_IMU)
    {
        fsSettings["imu_topic"] >> IMU_TOPIC;
        printf("IMU_TOPIC: %s\n", IMU_TOPIC.c_str());
        ACC_N = fsSettings["acc_n"];
        ACC_W = fsSettings["acc_w"];
        GYR_N = fsSettings["gyr_n"];
        GYR_W = fsSettings["gyr_w"];
        G.z() = fsSettings["g_norm"];
    }

    SOLVER_TIME = fsSettings["max_solver_time"];
    NUM_ITERATIONS = fsSettings["max_num_iterations"];
    MIN_PARALLAX = fsSettings["keyframe_parallax"];
    MIN_PARALLAX = MIN_PARALLAX / FOCAL_LENGTH;

    fsSettings["output_path"] >> OUTPUT_FOLDER;
    VINS_RESULT_PATH = OUTPUT_FOLDER + "/stamped_traj_estimate.txt";

    std::cout << "result path " << VINS_RESULT_PATH << std::endl;
    std::ofstream foutC(VINS_RESULT_PATH, std::ios::out);
    if (!foutC || foutC.bad() || foutC.fail())
        std::cout << "VINS_RESULT_PATH not opened! Check if the path exists." << std::endl;
    foutC.close();

    ESTIMATE_EXTRINSIC = fsSettings["estimate_extrinsic"];
    if (ESTIMATE_EXTRINSIC == 2)
    {
        RCLCPP_WARN(vinsLogger(), "have no prior about extrinsic param, calibrate extrinsic param");
        RIC.push_back(Eigen::Matrix3d::Identity());
        TIC.push_back(Eigen::Vector3d::Zero());
        EX_CALIB_RESULT_PATH = OUTPUT_FOLDER + "/extrinsic_parameter.txt";
    }
    else
    {
        if (ESTIMATE_EXTRINSIC == 1)
        {
            RCLCPP_WARN(vinsLogger(), " Optimize extrinsic param around initial guess!");
            EX_CALIB_RESULT_PATH = OUTPUT_FOLDER + "/extrinsic_parameter.txt";
        }
        if (ESTIMATE_EXTRINSIC == 0)
            RCLCPP_WARN(vinsLogger(), " fix extrinsic param ");

        cv::Mat cv_T;
        fsSettings["body_T_cam0"] >> cv_T;
        Eigen::Matrix4d T;
        cv::cv2eigen(cv_T, T);
        RIC.push_back(T.block<3, 3>(0, 0));
        TIC.push_back(T.block<3, 1>(0, 3));
    }

    NUM_OF_CAM = fsSettings["num_of_cam"];
    printf("camera number %d\n", NUM_OF_CAM);

    if (NUM_OF_CAM != 1 && NUM_OF_CAM != 2)
    {
        printf("num_of_cam should be 1 or 2\n");
        assert(0);
    }

    int pn = config_file.find_last_of('/');
    std::string configPath = config_file.substr(0, pn);

    std::string cam0Calib;
    fsSettings["cam0_calib"] >> cam0Calib;
    std::string cam0Path = configPath + "/" + cam0Calib;
    CAM_NAMES.push_back(cam0Path);

    if (NUM_OF_CAM == 2)
    {
        STEREO = 1;
        std::string cam1Calib;
        fsSettings["cam1_calib"] >> cam1Calib;
        std::string cam1Path = configPath + "/" + cam1Calib;
        CAM_NAMES.push_back(cam1Path);

        cv::Mat cv_T;
        fsSettings["body_T_cam1"] >> cv_T;
        Eigen::Matrix4d T;
        cv::cv2eigen(cv_T, T);
        RIC.push_back(T.block<3, 3>(0, 0));
        TIC.push_back(T.block<3, 1>(0, 3));
    }

    INIT_DEPTH = 5.0;
    BIAS_ACC_THRESHOLD = 0.1;
    BIAS_GYR_THRESHOLD = 0.1;

    TD = fsSettings["td"];
    ESTIMATE_TD = fsSettings["estimate_td"];
    if (ESTIMATE_TD)
        RCLCPP_INFO_STREAM(vinsLogger(), "Unsynchronized sensors, online estimate time offset, initial td: " << TD);
    else
        RCLCPP_INFO_STREAM(vinsLogger(), "Synchronized sensors, fix time offset: " << TD);

    const int default_row = fsSettings["image_height"].empty() ? 480 : static_cast<int>(fsSettings["image_height"]);
    const int default_col = fsSettings["image_width"].empty() ? 640 : static_cast<int>(fsSettings["image_width"]);
    ROW = declareOrGetParam<int>(node, "image_height", default_row);
    COL = declareOrGetParam<int>(node, "image_width", default_col);
    RCLCPP_INFO(vinsLogger(), "ROW: %d COL: %d ", ROW, COL);

    if (!USE_IMU)
    {
        ESTIMATE_EXTRINSIC = 0;
        ESTIMATE_TD = 0;
        printf("no imu, fix extrinsic param; no time offset calibration\n");
    }

    fsSettings.release();
}
