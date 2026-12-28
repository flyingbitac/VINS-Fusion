/*******************************************************
 * Copyright (C) 2019, Aerial Robotics Group, Hong Kong University of Science and Technology
 * 
 * This file is part of VINS.
 * 
 * Licensed under the GNU General Public License v3.0;
 * you may not use this file except in compliance with the License.
 *******************************************************/

#include "parameters.h"

#include <filesystem>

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
int MAX_CNT = 150;
int MIN_DIST = 30;
double F_THRESHOLD = 1.0;
int SHOW_TRACK = 0;
int FLOW_BACK = 1;
std::string FRONTEND_BACKEND = "auto";
bool RKGPU_TIMING = false;

void readParameters(std::string config_file, const ParameterOverrides &overrides)
{
    FILE *fh = std::fopen(config_file.c_str(), "r");
    if (fh == NULL)
    {
        ROS_ERROR("config_file doesn't exist; wrong config_file path: %s", config_file.c_str());
        ROS_BREAK();
        return;
    }
    std::fclose(fh);

    cv::FileStorage fsSettings(config_file, cv::FileStorage::READ);
    if (!fsSettings.isOpened())
    {
        std::cerr << "ERROR: Wrong path to settings: " << config_file << std::endl;
        ROS_BREAK();
        return;
    }

    RIC.clear();
    TIC.clear();
    CAM_NAMES.clear();

    fsSettings["image0_topic"] >> IMAGE0_TOPIC;
    fsSettings["image1_topic"] >> IMAGE1_TOPIC;

    MAX_CNT = overrides.max_cnt;
    if (!fsSettings["max_cnt"].empty() && overrides.max_cnt <= 0)
        MAX_CNT = static_cast<int>(fsSettings["max_cnt"]);
    if (MAX_CNT <= 0)
        MAX_CNT = 150;

    MIN_DIST = fsSettings["min_dist"];
    F_THRESHOLD = fsSettings["F_threshold"];
    SHOW_TRACK = overrides.show_track;
    FLOW_BACK = fsSettings["flow_back"];

    FRONTEND_BACKEND = overrides.frontend_backend;
    RKGPU_TIMING = overrides.rkgpu_timing;
    if (FRONTEND_BACKEND != "auto" && FRONTEND_BACKEND != "rkgpu" && FRONTEND_BACKEND != "cpu")
    {
        ROS_WARN_STREAM("Unknown frontend_backend='" << FRONTEND_BACKEND << "'; using cpu");
        FRONTEND_BACKEND = "cpu";
    }
    ROS_INFO_STREAM("Feature tracker frontend_backend: " << FRONTEND_BACKEND
                    << " (rkgpu_timing=" << (RKGPU_TIMING ? "true" : "false") << ")");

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
    if (OUTPUT_FOLDER.empty())
        OUTPUT_FOLDER = "/tmp/vins_outputs";
    try
    {
        std::filesystem::create_directories(OUTPUT_FOLDER);
    }
    catch (...)
    {
        OUTPUT_FOLDER = "/tmp/vins_outputs";
        std::error_code ec;
        std::filesystem::create_directories(OUTPUT_FOLDER, ec);
    }
    VINS_RESULT_PATH = OUTPUT_FOLDER + "/vio.txt";
    std::cout << "result path " << VINS_RESULT_PATH << std::endl;

    ESTIMATE_EXTRINSIC = fsSettings["estimate_extrinsic"];
    if (ESTIMATE_EXTRINSIC == 2)
    {
        ROS_WARN("have no prior about extrinsic param, calibrate extrinsic param");
        RIC.push_back(Eigen::Matrix3d::Identity());
        TIC.push_back(Eigen::Vector3d::Zero());
        EX_CALIB_RESULT_PATH = OUTPUT_FOLDER + "/extrinsic_parameter.csv";
    }
    else
    {
        if (ESTIMATE_EXTRINSIC == 1)
        {
            ROS_WARN(" Optimize extrinsic param around initial guess!");
            EX_CALIB_RESULT_PATH = OUTPUT_FOLDER + "/extrinsic_parameter.txt";
        }
        if (ESTIMATE_EXTRINSIC == 0)
            ROS_WARN(" fix extrinsic param ");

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

    int pn = static_cast<int>(config_file.find_last_of('/'));
    std::string configPath = (pn >= 0) ? config_file.substr(0, static_cast<size_t>(pn)) : ".";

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
    else
    {
        STEREO = 0;
    }

    INIT_DEPTH = 5.0;
    BIAS_ACC_THRESHOLD = 0.1;
    BIAS_GYR_THRESHOLD = 0.1;

    TD = fsSettings["td"];
    ESTIMATE_TD = fsSettings["estimate_td"];
    if (ESTIMATE_TD)
        ROS_INFO_STREAM("Unsynchronized sensors, online estimate time offset, initial td: " << TD);
    else
        ROS_INFO_STREAM("Synchronized sensors, fix time offset: " << TD);

    ROW = overrides.image_height;
    COL = overrides.image_width;
    if (!fsSettings["image_height"].empty() && overrides.image_height <= 0)
        ROW = static_cast<int>(fsSettings["image_height"]);
    if (!fsSettings["image_width"].empty() && overrides.image_width <= 0)
        COL = static_cast<int>(fsSettings["image_width"]);
    if (ROW <= 0) ROW = 480;
    if (COL <= 0) COL = 640;
    ROS_INFO("ROW: %d COL: %d MAX_CNT: %d SHOW_TRACK: %d", ROW, COL, MAX_CNT, SHOW_TRACK);

    if (!USE_IMU)
    {
        ESTIMATE_EXTRINSIC = 0;
        ESTIMATE_TD = 0;
        printf("no imu, fix extrinsic param; no time offset calibration\n");
    }

    fsSettings.release();
}
