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

#pragma once

#include <cstdio>
#include <iostream>
#include <queue>
#include <execinfo.h>
#include <csignal>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <thread>
#include <unordered_map>
#include <vector>

#include <opencv2/opencv.hpp>
#include <eigen3/Eigen/Dense>

#include "camodocal/camera_models/CameraFactory.h"
#include "camodocal/camera_models/CataCamera.h"
#include "camodocal/camera_models/PinholeCamera.h"
#include "../estimator/parameters.h"
#include "../utility/tic_toc.h"
#include "../utility/vins_profiler.h"
#include "rkgpu_gftt.h"
#include "undistort_lut.h"
#include "fast_gftt_neon.h"
#include "fast_pyrlk_neon.h"

using namespace std;
using namespace camodocal;
using namespace Eigen;

bool inBorder(const cv::Point2f &pt);
void reduceVector(vector<cv::Point2f> &v, vector<uchar> status);
void reduceVector(vector<int> &v, vector<uchar> status);

class FeatureTracker
{
public:
    FeatureTracker();
    ~FeatureTracker();
    map<int, vector<pair<int, Eigen::Matrix<double, 7, 1>>>> trackImage(
        double _cur_time,
        const cv::Mat &_img,
        const cv::Mat &_img1 = cv::Mat(),
        bool need_output = true);
    void setMask();
    void materializeMask();
    void readIntrinsicParameter(const vector<string> &calib_file);
    void showUndistortion(const string &name);
    void rejectWithF();
    void undistortedPoints();
    vector<cv::Point2f> undistortedPts(vector<cv::Point2f> &pts, camodocal::CameraPtr cam);
    void undistortedPtsFast(const vector<cv::Point2f> &pts, size_t cam_idx, vector<cv::Point2f> &out);
    vector<cv::Point2f> ptsVelocity(vector<int> &ids, vector<cv::Point2f> &pts,
                                    map<int, cv::Point2f> &cur_id_pts, map<int, cv::Point2f> &prev_id_pts);
    void ptsVelocityFast(const vector<int> &ids_in,
                         const vector<cv::Point2f> &pts_in,
                         double dt,
                         std::unordered_map<int, cv::Point2f> &cur_id_pts,
                         const std::unordered_map<int, cv::Point2f> &prev_id_pts,
                         vector<cv::Point2f> &vel_out);
    void showTwoImage(const cv::Mat &img1, const cv::Mat &img2,
                      vector<cv::Point2f> pts1, vector<cv::Point2f> pts2);
    void drawTrack(const cv::Mat &imLeft, const cv::Mat &imRight,
                   vector<int> &curLeftIds,
                   vector<cv::Point2f> &curLeftPts,
                   vector<cv::Point2f> &curRightPts,
                   map<int, cv::Point2f> &prevLeftPtsMap);
    void setPrediction(map<int, Eigen::Vector3d> &predictPts);
    double distance(cv::Point2f &pt1, cv::Point2f &pt2);
    void removeOutliers(set<int> &removePtsIds);
    cv::Mat getTrackImage();
    void warmupGpu();
    void shutdownGpu();
    bool inBorder(const cv::Point2f &pt);

    int row, col;
    cv::Mat imTrack;
    cv::Mat mask;
    cv::Mat fisheye_mask;
    cv::Mat prev_img, cur_img;
    std::vector<cv::Mat> prev_pyr, cur_pyr, right_pyr;
    vector<cv::Point2f> n_pts;
    vector<cv::Point2f> predict_pts;
    vector<cv::Point2f> predict_pts_debug;
    vector<cv::Point2f> prev_pts, cur_pts, cur_right_pts;
    vector<cv::Point2f> prev_un_pts, cur_un_pts, cur_un_right_pts;
    vector<cv::Point2f> pts_velocity, right_pts_velocity;
    vector<int> ids, ids_right;
    vector<int> track_cnt;
    map<int, cv::Point2f> cur_un_pts_map, prev_un_pts_map;
    map<int, cv::Point2f> cur_un_right_pts_map, prev_un_right_pts_map;
    std::unordered_map<int, cv::Point2f> cur_un_pts_umap, prev_un_pts_umap;
    std::unordered_map<int, cv::Point2f> cur_un_right_pts_umap, prev_un_right_pts_umap;
    std::unordered_map<int, cv::Point2f> prev_delta_uv_umap;
    std::unordered_map<int, cv::Point2f> prev_stereo_disp_umap;
    map<int, cv::Point2f> prevLeftPtsMap;
    vector<camodocal::CameraPtr> m_camera;
    std::vector<vins_frontend::UndistortLUT> m_undist_lut;
    double cur_time;
    double prev_time;
    double prev_right_time;
    bool has_prev_right;
    bool stereo_cam;
    int n_id;
    bool hasPrediction;
    std::unique_ptr<RkGpuGftt> rkgpu_gftt;
    bool rkgpu_disabled;
    bool rkgpu_renderer_logged;
    size_t rkgpu_fallback_count;

private:
    // Reusable scratch structures for zero-alloc grid-based setMask & scanline mask fill
    struct GridPoint { int x; int y; };
    std::vector<std::vector<GridPoint>> occ_grid_;
    int occ_grid_cols_ = 0;
    int occ_grid_rows_ = 0;
    int occ_cell_size_ = 0;
    int cached_circle_radius_ = -1;
    std::vector<int> circle_dx_;
    bool skip_odd_stereo_ = true;
    bool use_fast_gftt_ = true;
    bool use_fast_lk_ = true;
    bool use_pred_lk_ = true;
    bool use_fast_stereo_lk_ = true;
    bool use_fe_helper_ = true;
    vins_frontend::FastGfttNeon fast_gftt_;

    // Persistent 1-thread frontend helper (zero pthread_create/frame) for overlapping
    // stereo right_pyr build and 2-way lock-free FastPyrLKNeon split on even frames.
    std::thread helper_thread_;
    std::mutex helper_mtx_;
    std::condition_variable helper_cv_;
    std::condition_variable helper_done_cv_;
    std::function<void()> helper_task_;
    bool helper_busy_ = false;
    bool helper_stop_ = false;

    void startHelperThread();
    void stopHelperThread();
    void submitHelper(std::function<void()> fn);
    void waitHelper();

    void ensureCircleTable(int radius);
};
