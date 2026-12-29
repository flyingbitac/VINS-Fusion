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

#include "feature_tracker.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <pthread.h>

namespace
{

inline float distSq(const cv::Point2f &pt1, const cv::Point2f &pt2)
{
    const float dx = pt1.x - pt2.x;
    const float dy = pt1.y - pt2.y;
    return dx * dx + dy * dy;
}

bool readEnvBoolDefault(const char *name, bool default_val)
{
    const char *v = std::getenv(name);
    if (!v || v[0] == '\0')
        return default_val;
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0)
        return false;
    return true;
}

} // namespace

bool FeatureTracker::inBorder(const cv::Point2f &pt)
{
    const int BORDER_SIZE = 1;
    int img_x = cvRound(pt.x);
    int img_y = cvRound(pt.y);
    return BORDER_SIZE <= img_x && img_x < col - BORDER_SIZE && BORDER_SIZE <= img_y && img_y < row - BORDER_SIZE;
}

double distance(cv::Point2f pt1, cv::Point2f pt2)
{
    double dx = pt1.x - pt2.x;
    double dy = pt1.y - pt2.y;
    return std::sqrt(dx * dx + dy * dy);
}

void reduceVector(vector<cv::Point2f> &v, vector<uchar> status)
{
    int j = 0;
    for (int i = 0; i < int(v.size()); i++)
        if (status[i])
            v[j++] = v[i];
    v.resize(j);
}

void reduceVector(vector<int> &v, vector<uchar> status)
{
    int j = 0;
    for (int i = 0; i < int(v.size()); i++)
        if (status[i])
            v[j++] = v[i];
    v.resize(j);
}

FeatureTracker::FeatureTracker()
{
    row = 0;
    col = 0;
    cur_time = 0.0;
    prev_time = 0.0;
    prev_right_time = 0.0;
    has_prev_right = false;
    stereo_cam = 0;
    n_id = 0;
    hasPrediction = false;
    rkgpu_gftt.reset(new RkGpuGftt());
    rkgpu_disabled = false;
    rkgpu_renderer_logged = false;
    rkgpu_fallback_count = 0;
    skip_odd_stereo_ = readEnvBoolDefault("VINS_SKIP_ODD_STEREO", true);
    use_fast_gftt_ = readEnvBoolDefault("VINS_FAST_GFTT", true);
#if defined(__aarch64__)
    use_fast_lk_ = readEnvBoolDefault("VINS_FAST_LK", true);
#else
    use_fast_lk_ = readEnvBoolDefault("VINS_FAST_LK", false);
#endif
    use_pred_lk_ = readEnvBoolDefault("VINS_PRED_LK", true);
    use_fast_stereo_lk_ = readEnvBoolDefault("VINS_FAST_STEREO_LK", true);
    use_fe_helper_ = readEnvBoolDefault("VINS_FE_HELPER", false);
    cur_un_pts_umap.reserve(256);
    prev_un_pts_umap.reserve(256);
    cur_un_right_pts_umap.reserve(256);
    prev_un_right_pts_umap.reserve(256);
    prev_delta_uv_umap.reserve(256);
    prev_stereo_disp_umap.reserve(256);
    if (use_fe_helper_)
        startHelperThread();
}

FeatureTracker::~FeatureTracker()
{
    stopHelperThread();
}

void FeatureTracker::startHelperThread()
{
    if (helper_thread_.joinable())
        return;
    helper_stop_ = false;
    helper_busy_ = false;
    helper_thread_ = std::thread([this]() {
        pthread_setname_np(pthread_self(), "vins_fe_w1");
        while (true)
        {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lk(helper_mtx_);
                helper_cv_.wait(lk, [this]() { return helper_stop_ || helper_busy_; });
                if (helper_stop_ && !helper_busy_)
                    break;
                task = std::move(helper_task_);
            }
            if (task)
                task();
            {
                std::lock_guard<std::mutex> lk(helper_mtx_);
                helper_busy_ = false;
            }
            helper_done_cv_.notify_one();
        }
    });
}

void FeatureTracker::stopHelperThread()
{
    if (!helper_thread_.joinable())
        return;
    {
        std::lock_guard<std::mutex> lk(helper_mtx_);
        helper_stop_ = true;
    }
    helper_cv_.notify_all();
    helper_thread_.join();
}

void FeatureTracker::submitHelper(std::function<void()> fn)
{
    {
        std::lock_guard<std::mutex> lk(helper_mtx_);
        helper_task_ = std::move(fn);
        helper_busy_ = true;
    }
    helper_cv_.notify_one();
}

void FeatureTracker::waitHelper()
{
    std::unique_lock<std::mutex> lk(helper_mtx_);
    helper_done_cv_.wait(lk, [this]() { return !helper_busy_; });
}

void FeatureTracker::warmupGpu()
{
    if (FRONTEND_BACKEND != "cpu" && !rkgpu_disabled && rkgpu_gftt && ROW > 0 && COL > 0)
    {
        cv::Mat dummy(ROW, COL, CV_8UC1, cv::Scalar(128));
        std::string err;
        if (rkgpu_gftt->submitAsync(dummy, 0.01, err))
        {
            rkgpu_gftt->discardAsync();
            if (!rkgpu_renderer_logged)
            {
                ROS_INFO_STREAM("RK GPU GFTT enabled; renderer=" << rkgpu_gftt->renderer());
                rkgpu_renderer_logged = true;
            }
        }
    }
}

void FeatureTracker::shutdownGpu()
{
    if (rkgpu_gftt)
        rkgpu_gftt->shutdown();
}

void FeatureTracker::ensureCircleTable(int radius)
{
    if (cached_circle_radius_ == radius)
        return;
    cached_circle_radius_ = radius;
    circle_dx_.resize(static_cast<size_t>(radius) + 1);
    const int r2 = radius * radius;
    for (int dy = 0; dy <= radius; ++dy)
    {
        circle_dx_[dy] = static_cast<int>(std::floor(std::sqrt(static_cast<double>(r2 - dy * dy))));
    }
}

void FeatureTracker::setMask()
{
    // Fast spatial-grid non-maximum distance filtering (replaces 640x480 cv::Mat alloc + 150 cv::circle draws).
    // The 8UC1 cv::Mat mask is materialized lazily in materializeMask() only if GFTT actually needs it.
    struct TrackItem
    {
        int cnt;
        cv::Point2f pt;
        int id;
    };

    const size_t n = cur_pts.size();
    std::vector<TrackItem> items(n);
    for (size_t i = 0; i < n; ++i)
    {
        items[i] = {track_cnt[i], cur_pts[i], ids[i]};
    }

    std::sort(items.begin(), items.end(), [](const TrackItem &a, const TrackItem &b) {
        return a.cnt > b.cnt;
    });

    const int radius = std::max(1, MIN_DIST);
    const int radius2 = radius * radius;
    const int gcols = (col + radius - 1) / radius;
    const int grows = (row + radius - 1) / radius;

    if (gcols != occ_grid_cols_ || grows != occ_grid_rows_ || radius != occ_cell_size_)
    {
        occ_grid_cols_ = gcols;
        occ_grid_rows_ = grows;
        occ_cell_size_ = radius;
        occ_grid_.resize(static_cast<size_t>(gcols) * grows);
    }
    for (auto &cell : occ_grid_)
        cell.clear();

    cur_pts.clear();
    ids.clear();
    track_cnt.clear();

    for (const auto &it : items)
    {
        const int ix = cvRound(it.pt.x);
        const int iy = cvRound(it.pt.y);
        if (ix < 0 || ix >= col || iy < 0 || iy >= row)
            continue;

        const int gx = ix / radius;
        const int gy = iy / radius;
        const int gx0 = std::max(0, gx - 1);
        const int gx1 = std::min(gcols - 1, gx + 1);
        const int gy0 = std::max(0, gy - 1);
        const int gy1 = std::min(grows - 1, gy + 1);

        bool blocked = false;
        for (int cy = gy0; cy <= gy1 && !blocked; ++cy)
        {
            const size_t row_off = static_cast<size_t>(cy) * gcols;
            for (int cx = gx0; cx <= gx1; ++cx)
            {
                const auto &cell = occ_grid_[row_off + cx];
                for (const auto &gp : cell)
                {
                    const int dx = ix - gp.x;
                    const int dy = iy - gp.y;
                    if (dx * dx + dy * dy <= radius2)
                    {
                        blocked = true;
                        break;
                    }
                }
                if (blocked)
                    break;
            }
        }

        if (!blocked)
        {
            occ_grid_[static_cast<size_t>(gy) * gcols + gx].push_back({ix, iy});
            cur_pts.push_back(it.pt);
            ids.push_back(it.id);
            track_cnt.push_back(it.cnt);
        }
    }
}

void FeatureTracker::materializeMask()
{
    mask.create(row, col, CV_8UC1);
    std::memset(mask.data, 255, static_cast<size_t>(row) * static_cast<size_t>(col));

    const int radius = std::max(0, MIN_DIST);
    ensureCircleTable(radius);

    uchar *base = mask.data;
    const size_t stride = mask.step;
    for (const auto &pt : cur_pts)
    {
        const int cx = cvRound(pt.x);
        const int cy = cvRound(pt.y);
        const int y0 = std::max(0, cy - radius);
        const int y1 = std::min(row - 1, cy + radius);
        for (int y = y0; y <= y1; ++y)
        {
            const int dx = circle_dx_[std::abs(y - cy)];
            const int x0 = std::max(0, cx - dx);
            const int x1 = std::min(col - 1, cx + dx);
            if (x0 <= x1)
                std::memset(base + static_cast<size_t>(y) * stride + x0, 0, static_cast<size_t>(x1 - x0 + 1));
        }
    }
}

double FeatureTracker::distance(cv::Point2f &pt1, cv::Point2f &pt2)
{
    double dx = pt1.x - pt2.x;
    double dy = pt1.y - pt2.y;
    return std::sqrt(dx * dx + dy * dy);
}

map<int, vector<pair<int, Eigen::Matrix<double, 7, 1>>>> FeatureTracker::trackImage(
    double _cur_time, const cv::Mat &_img, const cv::Mat &_img1, bool need_output)
{
    const bool prof = vins_prof::isEnabled();
    vins_prof::FrontendTimings ft;
    vins_prof::Timer t_total, t_stage;
    t_total.start(prof);

    cur_time = _cur_time;
    const cv::Mat &curImg = _img;
    row = curImg.rows;
    col = curImg.cols;
    const cv::Mat &rightImg = _img1;

    // Async Mali-G52 GPU GFTT submission BEFORE pyramid + temporal PyrLK so GPU compute
    // (~14.3 ms) overlaps completely with CPU pyramid + LK tracking (~12-15 ms)!
    bool gpu_gftt_submitted = false;
    if (FRONTEND_BACKEND != "cpu" && !rkgpu_disabled)
    {
        t_stage.start(prof);
        std::string gpu_err;
        gpu_gftt_submitted = rkgpu_gftt->submitAsync(curImg, 0.01, gpu_err);
        ft.gftt += t_stage.elapsedMs();
        if (!gpu_gftt_submitted)
        {
            rkgpu_disabled = true;
            ++rkgpu_fallback_count;
            ROS_WARN_STREAM("RK GPU GFTT unavailable; permanently falling back to CPU"
                            << " (fallback_count=" << rkgpu_fallback_count << "): " << gpu_err);
        }
    }

    // Build cur_pyr ONCE (with Scharr derivatives, tryReuseInputImage=false for zero-copy safety).
    // On even stereo frames, overlap right_pyr build on persistent vins_fe_w1 thread (zero extra CPU%)!
    const bool run_stereo = !rightImg.empty() && stereo_cam &&
                            (need_output || SHOW_TRACK != 0 || !skip_odd_stereo_);
    bool right_pyr_async = false;
    t_stage.start(prof);
    const cv::Size win_size(21, 21);
    const cv::TermCriteria term_crit(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01);
    if (run_stereo && use_fe_helper_ && helper_thread_.joinable())
    {
        right_pyr_async = true;
        submitHelper([this, &rightImg, win_size]() {
            cv::buildOpticalFlowPyramid(rightImg, right_pyr, win_size, 3, true,
                                        cv::BORDER_REFLECT_101, cv::BORDER_CONSTANT, false);
        });
    }
    auto runPyrLK = [this, &win_size, &term_crit, &right_pyr_async](
                        const std::vector<cv::Mat> &p0,
                        const std::vector<cv::Mat> &p1,
                        const std::vector<cv::Point2f> &pts0,
                        std::vector<cv::Point2f> &pts1,
                        std::vector<uchar> &st,
                        int max_level,
                        bool use_init) {
        if (use_fast_lk_)
        {
            const size_t npts = pts0.size();
            if (npts == 0)
            {
                pts1.clear();
                st.clear();
                return;
            }
            if (!use_init || pts1.size() != npts)
                pts1 = pts0;
            st.assign(npts, 1);

            if (use_fe_helper_ && !right_pyr_async && helper_thread_.joinable() && npts >= 36)
            {
                const size_t mid = npts / 2;
                submitHelper([&]() {
                    vins_frontend::FastPyrLKNeon::calcRange(
                        p0, p1, pts0, pts1, st, mid, npts, max_level, 30, 0.01f, use_init, 1e-4f);
                });
                vins_frontend::FastPyrLKNeon::calcRange(
                    p0, p1, pts0, pts1, st, 0, mid, max_level, 30, 0.01f, use_init, 1e-4f);
                waitHelper();
            }
            else
            {
                vins_frontend::FastPyrLKNeon::calcRange(
                    p0, p1, pts0, pts1, st, 0, npts, max_level, 30, 0.01f, use_init, 1e-4f);
            }
        }
        else
        {
            vector<float> err_tmp;
            if (use_init)
                cv::calcOpticalFlowPyrLK(p0, p1, pts0, pts1, st, err_tmp, win_size, max_level,
                                         term_crit, cv::OPTFLOW_USE_INITIAL_FLOW);
            else
                cv::calcOpticalFlowPyrLK(p0, p1, pts0, pts1, st, err_tmp, win_size, max_level);
        }
    };
    cv::buildOpticalFlowPyramid(curImg, cur_pyr, win_size, 3, true,
                                cv::BORDER_REFLECT_101, cv::BORDER_CONSTANT, false);
    if (right_pyr_async)
    {
        waitHelper();
        right_pyr_async = false;
    }
    ft.pyr_build = t_stage.elapsedMs();

    cur_pts.clear();

    if (!prev_pts.empty() && !prev_pyr.empty())
    {
        vector<uchar> status;

        t_stage.start(prof);
        if (hasPrediction)
        {
            cur_pts = predict_pts;
            runPyrLK(prev_pyr, cur_pyr, prev_pts, cur_pts, status, 1, true);
            int succ_num = 0;
            for (size_t i = 0; i < status.size(); i++)
            {
                if (status[i])
                    succ_num++;
            }
            if (succ_num < 10)
            {
                runPyrLK(prev_pyr, cur_pyr, prev_pts, cur_pts, status, 3, false);
            }
        }
        else if (use_pred_lk_ && !prev_delta_uv_umap.empty())
        {
            // Lossless velocity-seeded maxLevel=1 PyrLK with automatic per-point maxLevel=3 fallback
            const size_t n_prev = prev_pts.size();
            cur_pts.resize(n_prev);
            status.assign(n_prev, 0);

            vector<cv::Point2f> pred_prev, pred_cur;
            vector<size_t> pred_idx, fb_idx;
            pred_prev.reserve(n_prev);
            pred_cur.reserve(n_prev);
            pred_idx.reserve(n_prev);
            fb_idx.reserve(n_prev);

            const float max_x = static_cast<float>(col - 2);
            const float max_y = static_cast<float>(row - 2);
            for (size_t i = 0; i < n_prev; ++i)
            {
                auto it = prev_delta_uv_umap.find(ids[i]);
                if (it != prev_delta_uv_umap.end())
                {
                    cv::Point2f guess = prev_pts[i] + it->second;
                    guess.x = std::max(1.0f, std::min(max_x, guess.x));
                    guess.y = std::max(1.0f, std::min(max_y, guess.y));
                    pred_prev.push_back(prev_pts[i]);
                    pred_cur.push_back(guess);
                    pred_idx.push_back(i);
                }
                else
                {
                    fb_idx.push_back(i);
                }
            }

            if (!pred_prev.empty())
            {
                vector<uchar> pred_st;
                runPyrLK(prev_pyr, cur_pyr, pred_prev, pred_cur, pred_st, 1, true);
                for (size_t k = 0; k < pred_idx.size(); ++k)
                {
                    const size_t idx = pred_idx[k];
                    if (pred_st[k] && inBorder(pred_cur[k]))
                    {
                        cur_pts[idx] = pred_cur[k];
                        status[idx] = 1;
                    }
                    else
                    {
                        fb_idx.push_back(idx);
                    }
                }
            }

            if (!fb_idx.empty())
            {
                vector<cv::Point2f> fb_prev(fb_idx.size()), fb_cur;
                for (size_t k = 0; k < fb_idx.size(); ++k)
                    fb_prev[k] = prev_pts[fb_idx[k]];
                vector<uchar> fb_st;
                runPyrLK(prev_pyr, cur_pyr, fb_prev, fb_cur, fb_st, 3, false);
                for (size_t k = 0; k < fb_idx.size(); ++k)
                {
                    const size_t idx = fb_idx[k];
                    cur_pts[idx] = fb_cur[k];
                    status[idx] = fb_st[k];
                }
            }
        }
        else
        {
            runPyrLK(prev_pyr, cur_pyr, prev_pts, cur_pts, status, 3, false);
        }
        ft.lk_fwd = t_stage.elapsedMs();

        // Reverse check on surviving in-border points only (mathematically identical to running on all points)
        t_stage.start(prof);
        if (FLOW_BACK)
        {
            vector<cv::Point2f> fwd_cur_pts;
            vector<cv::Point2f> rev_pts;
            vector<size_t> fwd_indices;
            fwd_cur_pts.reserve(cur_pts.size());
            rev_pts.reserve(cur_pts.size());
            fwd_indices.reserve(cur_pts.size());

            for (size_t i = 0; i < status.size(); ++i)
            {
                if (status[i] && inBorder(cur_pts[i]))
                {
                    fwd_cur_pts.push_back(cur_pts[i]);
                    rev_pts.push_back(prev_pts[i]);
                    fwd_indices.push_back(i);
                }
                else
                {
                    status[i] = 0;
                }
            }

            if (!fwd_cur_pts.empty())
            {
                vector<uchar> reverse_status;
                runPyrLK(cur_pyr, prev_pyr, fwd_cur_pts, rev_pts, reverse_status, 1, true);
                for (size_t k = 0; k < fwd_indices.size(); ++k)
                {
                    const size_t idx = fwd_indices[k];
                    if (!(reverse_status[k] && distSq(prev_pts[idx], rev_pts[k]) <= 0.25f))
                    {
                        status[idx] = 0;
                    }
                }
            }
        }
        else
        {
            for (int i = 0; i < int(cur_pts.size()); i++)
                if (status[i] && !inBorder(cur_pts[i]))
                    status[i] = 0;
        }
        ft.lk_rev = t_stage.elapsedMs();

        reduceVector(prev_pts, status);
        reduceVector(cur_pts, status);
        reduceVector(ids, status);
        reduceVector(track_cnt, status);

        // Save per-feature pixel motion delta for next frame's lossless velocity-seeded PyrLK
        prev_delta_uv_umap.clear();
        for (size_t i = 0; i < ids.size(); ++i)
        {
            prev_delta_uv_umap.emplace(ids[i], cur_pts[i] - prev_pts[i]);
        }
    }
    else
    {
        prev_delta_uv_umap.clear();
    }

    for (auto &n : track_cnt)
        n++;

    {
        t_stage.start(prof);
        setMask();
        ft.set_mask = t_stage.elapsedMs();

        t_stage.start(prof);
        int n_max_cnt = MAX_CNT - static_cast<int>(cur_pts.size());
        if (n_max_cnt > 0)
        {
            bool detected_on_gpu = false;
            if (gpu_gftt_submitted)
            {
                RkGpuGfttTiming timing;
                std::string error;
                detected_on_gpu = rkgpu_gftt->finishAsync(&cur_pts, cv::Mat(), n_max_cnt,
                                                          0.01, MIN_DIST, n_pts,
                                                          timing, error);
                if (detected_on_gpu)
                {
                    if (!rkgpu_renderer_logged)
                    {
                        ROS_INFO_STREAM("RK GPU GFTT enabled; renderer=" << rkgpu_gftt->renderer());
                        rkgpu_renderer_logged = true;
                    }
                    if (RKGPU_TIMING)
                    {
                        ROS_INFO_STREAM_THROTTLE(5.0,
                            "RK GPU GFTT response=" << timing.response_ms
                            << " ms selection=" << timing.selection_ms
                            << " ms total=" << timing.total_ms
                            << " new_points=" << n_pts.size()
                            << " fallback_count=" << rkgpu_fallback_count);
                    }
                }
                else
                {
                    rkgpu_disabled = true;
                    ++rkgpu_fallback_count;
                    ROS_WARN_STREAM("RK GPU GFTT unavailable; permanently falling back to CPU"
                                    << " (fallback_count=" << rkgpu_fallback_count << "): " << error);
                }
            }
            if (!detected_on_gpu)
            {
                if (use_fast_gftt_)
                {
                    fast_gftt_.detectWithExisting(curImg, cur_pts, n_max_cnt, 0.01, MIN_DIST, n_pts);
                }
                else
                {
                    materializeMask();
                    cv::goodFeaturesToTrack(curImg, n_pts, n_max_cnt, 0.01, MIN_DIST, mask);
                }
            }
        }
        else
        {
            if (gpu_gftt_submitted)
                rkgpu_gftt->discardAsync();
            n_pts.clear();
        }
        ft.gftt += t_stage.elapsedMs();

        for (const auto &p : n_pts)
        {
            cur_pts.push_back(p);
            ids.push_back(n_id++);
            track_cnt.push_back(1);
        }
    }

    t_stage.start(prof);
    undistortedPtsFast(cur_pts, 0, cur_un_pts);
    const double dt_left = cur_time - prev_time;
    ptsVelocityFast(ids, cur_un_pts, dt_left, cur_un_pts_umap, prev_un_pts_umap, pts_velocity);
    ft.undist = t_stage.elapsedMs();

    if (run_stereo)
    {
        ids_right.clear();
        cur_right_pts.clear();
        cur_un_right_pts.clear();
        right_pts_velocity.clear();
        cur_un_right_pts_umap.clear();

        if (!cur_pts.empty())
        {
            t_stage.start(prof);
            if (!(use_fe_helper_ && helper_thread_.joinable()))
            {
                cv::buildOpticalFlowPyramid(rightImg, right_pyr, win_size, 3, true,
                                            cv::BORDER_REFLECT_101, cv::BORDER_CONSTANT, false);
            }
            ft.stereo_pyr = t_stage.elapsedMs();

            vector<uchar> status;
            vector<float> err;

            t_stage.start(prof);
            if (use_fast_stereo_lk_ && !prev_stereo_disp_umap.empty())
            {
                // Disparity-seeded maxLevel=1 stereo LK with automatic per-point maxLevel=3 fallback
                const size_t n_cur = cur_pts.size();
                cur_right_pts.resize(n_cur);
                status.assign(n_cur, 0);

                vector<cv::Point2f> known_l, known_r;
                vector<size_t> known_idx, fb_idx;
                known_l.reserve(n_cur);
                known_r.reserve(n_cur);
                known_idx.reserve(n_cur);
                fb_idx.reserve(n_cur);

                const float max_x = static_cast<float>(col - 2);
                const float max_y = static_cast<float>(row - 2);
                for (size_t i = 0; i < n_cur; ++i)
                {
                    auto it = prev_stereo_disp_umap.find(ids[i]);
                    if (it != prev_stereo_disp_umap.end())
                    {
                        cv::Point2f guess = cur_pts[i] + it->second;
                        guess.x = std::max(1.0f, std::min(max_x, guess.x));
                        guess.y = std::max(1.0f, std::min(max_y, guess.y));
                        known_l.push_back(cur_pts[i]);
                        known_r.push_back(guess);
                        known_idx.push_back(i);
                    }
                    else
                    {
                        fb_idx.push_back(i);
                    }
                }

                if (!known_l.empty())
                {
                    vector<uchar> known_st;
                    runPyrLK(cur_pyr, right_pyr, known_l, known_r, known_st, 1, true);
                    for (size_t k = 0; k < known_idx.size(); ++k)
                    {
                        const size_t idx = known_idx[k];
                        if (known_st[k] && inBorder(known_r[k]))
                        {
                            cur_right_pts[idx] = known_r[k];
                            status[idx] = 1;
                        }
                        else
                        {
                            fb_idx.push_back(idx);
                        }
                    }
                }

                if (!fb_idx.empty())
                {
                    vector<cv::Point2f> fb_l(fb_idx.size()), fb_r;
                    for (size_t k = 0; k < fb_idx.size(); ++k)
                        fb_l[k] = cur_pts[fb_idx[k]];
                    vector<uchar> fb_st;
                    runPyrLK(cur_pyr, right_pyr, fb_l, fb_r, fb_st, 3, false);
                    for (size_t k = 0; k < fb_idx.size(); ++k)
                    {
                        const size_t idx = fb_idx[k];
                        cur_right_pts[idx] = fb_r[k];
                        status[idx] = fb_st[k];
                    }
                }
            }
            else
            {
                runPyrLK(cur_pyr, right_pyr, cur_pts, cur_right_pts, status, 3, false);
            }
            ft.stereo_lk = t_stage.elapsedMs();

            t_stage.start(prof);
            if (FLOW_BACK)
            {
                vector<cv::Point2f> valid_right_pts;
                vector<cv::Point2f> reverseLeftPts;
                vector<size_t> valid_indices;
                valid_right_pts.reserve(cur_right_pts.size());
                reverseLeftPts.reserve(cur_right_pts.size());
                valid_indices.reserve(cur_right_pts.size());

                for (size_t i = 0; i < status.size(); ++i)
                {
                    if (status[i] && inBorder(cur_right_pts[i]))
                    {
                        valid_right_pts.push_back(cur_right_pts[i]);
                        reverseLeftPts.push_back(cur_pts[i]);
                        valid_indices.push_back(i);
                    }
                    else
                    {
                        status[i] = 0;
                    }
                }

                if (!valid_right_pts.empty())
                {
                    vector<uchar> statusRightLeft;
                    if (use_fast_stereo_lk_)
                    {
                        runPyrLK(right_pyr, cur_pyr, valid_right_pts, reverseLeftPts, statusRightLeft, 1, true);
                    }
                    else
                    {
                        runPyrLK(right_pyr, cur_pyr, valid_right_pts, reverseLeftPts, statusRightLeft, 3, false);
                    }
                    for (size_t k = 0; k < valid_indices.size(); ++k)
                    {
                        const size_t idx = valid_indices[k];
                        if (!(statusRightLeft[k] && distSq(cur_pts[idx], reverseLeftPts[k]) <= 0.25f))
                        {
                            status[idx] = 0;
                        }
                    }
                }
            }
            else
            {
                for (size_t i = 0; i < status.size(); ++i)
                    if (status[i] && !inBorder(cur_right_pts[i]))
                        status[i] = 0;
            }
            ft.stereo_rev = t_stage.elapsedMs();

            // Update per-feature stereo disparity map for next stereo frame's initial flow
            prev_stereo_disp_umap.clear();
            for (size_t i = 0; i < status.size(); ++i)
            {
                if (status[i])
                    prev_stereo_disp_umap.emplace(ids[i], cur_right_pts[i] - cur_pts[i]);
            }

            ids_right = ids;
            reduceVector(cur_right_pts, status);
            reduceVector(ids_right, status);

            t_stage.start(prof);
            undistortedPtsFast(cur_right_pts, 1, cur_un_right_pts);
            const double dt_right = has_prev_right ? (cur_time - prev_right_time) : 0.0;
            ptsVelocityFast(ids_right, cur_un_right_pts, dt_right,
                            cur_un_right_pts_umap, prev_un_right_pts_umap, right_pts_velocity);
            ft.undist += t_stage.elapsedMs();
        }
        prev_un_right_pts_umap.swap(cur_un_right_pts_umap);
        prev_right_time = cur_time;
        has_prev_right = true;
    }

    if (SHOW_TRACK)
    {
        drawTrack(curImg, rightImg, ids, cur_pts, cur_right_pts, prevLeftPtsMap);
        prevLeftPtsMap.clear();
        for (size_t i = 0; i < cur_pts.size(); i++)
            prevLeftPtsMap[ids[i]] = cur_pts[i];
    }

    // Carry cur_pyr forward to next frame as prev_pyr (O(1) swap, zero copy!)
    prev_pyr.swap(cur_pyr);
    prev_img.release();
    cur_img.release();
    prev_pts = cur_pts;
    prev_un_pts = cur_un_pts;
    prev_un_pts_umap.swap(cur_un_pts_umap);
    prev_time = cur_time;
    hasPrediction = false;

    map<int, vector<pair<int, Eigen::Matrix<double, 7, 1>>>> featureFrame;
    if (need_output)
    {
        for (size_t i = 0; i < ids.size(); i++)
        {
            const int feature_id = ids[i];
            Eigen::Matrix<double, 7, 1> xyz_uv_velocity;
            xyz_uv_velocity << cur_un_pts[i].x, cur_un_pts[i].y, 1.0,
                               cur_pts[i].x, cur_pts[i].y,
                               pts_velocity[i].x, pts_velocity[i].y;
            featureFrame[feature_id].emplace_back(0, xyz_uv_velocity);
        }

        if (run_stereo)
        {
            for (size_t i = 0; i < ids_right.size(); i++)
            {
                const int feature_id = ids_right[i];
                Eigen::Matrix<double, 7, 1> xyz_uv_velocity;
                xyz_uv_velocity << cur_un_right_pts[i].x, cur_un_right_pts[i].y, 1.0,
                                   cur_right_pts[i].x, cur_right_pts[i].y,
                                   right_pts_velocity[i].x, right_pts_velocity[i].y;
                featureFrame[feature_id].emplace_back(1, xyz_uv_velocity);
            }
        }
    }

    if (prof)
    {
        ft.track_total = t_total.elapsedMs();
        ft.log();
    }

    return featureFrame;
}

void FeatureTracker::rejectWithF()
{
    if (cur_pts.size() >= 8)
    {
        ROS_DEBUG("FM ransac begins");
        TicToc t_f;
        vector<cv::Point2f> un_cur_pts(cur_pts.size()), un_prev_pts(prev_pts.size());
        for (unsigned int i = 0; i < cur_pts.size(); i++)
        {
            Eigen::Vector3d tmp_p;
            m_camera[0]->liftProjective(Eigen::Vector2d(cur_pts[i].x, cur_pts[i].y), tmp_p);
            tmp_p.x() = FOCAL_LENGTH * tmp_p.x() / tmp_p.z() + col / 2.0;
            tmp_p.y() = FOCAL_LENGTH * tmp_p.y() / tmp_p.z() + row / 2.0;
            un_cur_pts[i] = cv::Point2f(tmp_p.x(), tmp_p.y());

            m_camera[0]->liftProjective(Eigen::Vector2d(prev_pts[i].x, prev_pts[i].y), tmp_p);
            tmp_p.x() = FOCAL_LENGTH * tmp_p.x() / tmp_p.z() + col / 2.0;
            tmp_p.y() = FOCAL_LENGTH * tmp_p.y() / tmp_p.z() + row / 2.0;
            un_prev_pts[i] = cv::Point2f(tmp_p.x(), tmp_p.y());
        }

        vector<uchar> status;
        cv::findFundamentalMat(un_cur_pts, un_prev_pts, cv::FM_RANSAC, F_THRESHOLD, 0.99, status);
        int size_a = cur_pts.size();
        (void)size_a;
        reduceVector(prev_pts, status);
        reduceVector(cur_pts, status);
        reduceVector(cur_un_pts, status);
        reduceVector(ids, status);
        reduceVector(track_cnt, status);
        ROS_DEBUG("FM ransac: %d -> %lu: %f", size_a, cur_pts.size(), 1.0 * cur_pts.size() / size_a);
        ROS_DEBUG("FM ransac costs: %fms", t_f.toc());
    }
}

void FeatureTracker::readIntrinsicParameter(const vector<string> &calib_file)
{
    m_camera.clear();
    m_undist_lut.clear();
    for (size_t i = 0; i < calib_file.size(); i++)
    {
        ROS_INFO("reading paramerter of camera %s", calib_file[i].c_str());
        camodocal::CameraPtr camera = CameraFactory::instance()->generateCameraFromYamlFile(calib_file[i]);
        m_camera.push_back(camera);
        vins_frontend::UndistortLUT lut;
        lut.init(camera);
        m_undist_lut.push_back(std::move(lut));
    }
    if (calib_file.size() == 2)
        stereo_cam = 1;
}

void FeatureTracker::showUndistortion(const string &name)
{
    cv::Mat undistortedImg(row + 600, col + 600, CV_8UC1, cv::Scalar(0));
    vector<Eigen::Vector2d> distortedp, undistortedp;
    for (int i = 0; i < col; i++)
        for (int j = 0; j < row; j++)
        {
            Eigen::Vector2d a(i, j);
            Eigen::Vector3d b;
            m_camera[0]->liftProjective(a, b);
            distortedp.push_back(a);
            undistortedp.push_back(Eigen::Vector2d(b.x() / b.z(), b.y() / b.z()));
        }
    for (int i = 0; i < int(undistortedp.size()); i++)
    {
        cv::Mat pp(3, 1, CV_32FC1);
        pp.at<float>(0, 0) = undistortedp[i].x() * FOCAL_LENGTH + col / 2;
        pp.at<float>(1, 0) = undistortedp[i].y() * FOCAL_LENGTH + row / 2;
        pp.at<float>(2, 0) = 1.0;
        if (pp.at<float>(1, 0) + 300 >= 0 && pp.at<float>(1, 0) + 300 < row + 600 &&
            pp.at<float>(0, 0) + 300 >= 0 && pp.at<float>(0, 0) + 300 < col + 600 && !cur_img.empty())
        {
            undistortedImg.at<uchar>(pp.at<float>(1, 0) + 300, pp.at<float>(0, 0) + 300) =
                cur_img.at<uchar>(distortedp[i].y(), distortedp[i].x());
        }
    }
}

void FeatureTracker::undistortedPtsFast(const vector<cv::Point2f> &pts, size_t cam_idx, vector<cv::Point2f> &out)
{
    if (cam_idx < m_undist_lut.size())
    {
        m_undist_lut[cam_idx].undistortPoints(pts, out);
        return;
    }
    out.resize(pts.size());
    for (size_t i = 0; i < pts.size(); ++i)
    {
        Eigen::Vector3d b;
        m_camera[cam_idx]->liftProjective(Eigen::Vector2d(pts[i].x, pts[i].y), b);
        out[i] = cv::Point2f(static_cast<float>(b.x() / b.z()), static_cast<float>(b.y() / b.z()));
    }
}

vector<cv::Point2f> FeatureTracker::undistortedPts(vector<cv::Point2f> &pts, camodocal::CameraPtr cam)
{
    vector<cv::Point2f> un_pts;
    un_pts.reserve(pts.size());
    for (size_t c = 0; c < m_camera.size(); ++c)
    {
        if (m_camera[c] == cam && c < m_undist_lut.size())
        {
            m_undist_lut[c].undistortPoints(pts, un_pts);
            return un_pts;
        }
    }
    for (unsigned int i = 0; i < pts.size(); i++)
    {
        Eigen::Vector2d a(pts[i].x, pts[i].y);
        Eigen::Vector3d b;
        cam->liftProjective(a, b);
        un_pts.push_back(cv::Point2f(b.x() / b.z(), b.y() / b.z()));
    }
    return un_pts;
}

void FeatureTracker::ptsVelocityFast(const vector<int> &ids_in,
                                     const vector<cv::Point2f> &pts_in,
                                     double dt,
                                     std::unordered_map<int, cv::Point2f> &cur_id_pts,
                                     const std::unordered_map<int, cv::Point2f> &prev_id_pts,
                                     vector<cv::Point2f> &vel_out)
{
    cur_id_pts.clear();
    const size_t n = ids_in.size();
    for (size_t i = 0; i < n; ++i)
    {
        cur_id_pts.emplace(ids_in[i], pts_in[i]);
    }

    vel_out.resize(n);
    if (!prev_id_pts.empty() && dt > 0.0)
    {
        const double inv_dt = 1.0 / dt;
        for (size_t i = 0; i < n; ++i)
        {
            auto it = prev_id_pts.find(ids_in[i]);
            if (it != prev_id_pts.end())
            {
                vel_out[i] = cv::Point2f(
                    static_cast<float>((pts_in[i].x - it->second.x) * inv_dt),
                    static_cast<float>((pts_in[i].y - it->second.y) * inv_dt));
            }
            else
            {
                vel_out[i] = cv::Point2f(0.0f, 0.0f);
            }
        }
    }
    else
    {
        for (size_t i = 0; i < n; ++i)
            vel_out[i] = cv::Point2f(0.0f, 0.0f);
    }
}

vector<cv::Point2f> FeatureTracker::ptsVelocity(vector<int> &ids_in, vector<cv::Point2f> &pts,
                                                map<int, cv::Point2f> &cur_id_pts, map<int, cv::Point2f> &prev_id_pts)
{
    vector<cv::Point2f> vel;
    cur_id_pts.clear();
    for (unsigned int i = 0; i < ids_in.size(); i++)
    {
        cur_id_pts.insert(make_pair(ids_in[i], pts[i]));
    }

    if (!prev_id_pts.empty())
    {
        double dt = cur_time - prev_time;
        vel.reserve(pts.size());
        for (unsigned int i = 0; i < pts.size(); i++)
        {
            auto it = prev_id_pts.find(ids_in[i]);
            if (it != prev_id_pts.end())
            {
                double v_x = (pts[i].x - it->second.x) / dt;
                double v_y = (pts[i].y - it->second.y) / dt;
                vel.push_back(cv::Point2f(v_x, v_y));
            }
            else
                vel.push_back(cv::Point2f(0, 0));
        }
    }
    else
    {
        vel.assign(pts.size(), cv::Point2f(0, 0));
    }
    return vel;
}

void FeatureTracker::drawTrack(const cv::Mat &imLeft, const cv::Mat &imRight,
                               vector<int> &curLeftIds,
                               vector<cv::Point2f> &curLeftPts,
                               vector<cv::Point2f> &curRightPts,
                               map<int, cv::Point2f> &prevLeftPtsMapIn)
{
    int cols = imLeft.cols;
    if (!imRight.empty() && stereo_cam)
        cv::hconcat(imLeft, imRight, imTrack);
    else
        imTrack = imLeft.clone();
    cv::cvtColor(imTrack, imTrack, cv::COLOR_GRAY2RGB);

    for (size_t j = 0; j < curLeftPts.size(); j++)
    {
        double len = std::min(1.0, 1.0 * track_cnt[j] / 20);
        cv::circle(imTrack, curLeftPts[j], 2, cv::Scalar(255 * (1 - len), 0, 255 * len), 2);
    }
    if (!imRight.empty() && stereo_cam)
    {
        for (size_t i = 0; i < curRightPts.size(); i++)
        {
            cv::Point2f rightPt = curRightPts[i];
            rightPt.x += cols;
            cv::circle(imTrack, rightPt, 2, cv::Scalar(0, 255, 0), 2);
        }
    }

    for (size_t i = 0; i < curLeftIds.size(); i++)
    {
        int id = curLeftIds[i];
        auto mapIt = prevLeftPtsMapIn.find(id);
        if (mapIt != prevLeftPtsMapIn.end())
        {
            cv::arrowedLine(imTrack, curLeftPts[i], mapIt->second, cv::Scalar(0, 255, 0), 1, 8, 0, 0.2);
        }
    }
}

void FeatureTracker::setPrediction(map<int, Eigen::Vector3d> &predictPts)
{
    hasPrediction = true;
    predict_pts.clear();
    predict_pts_debug.clear();
    predict_pts.reserve(ids.size());
    for (size_t i = 0; i < ids.size(); i++)
    {
        int id = ids[i];
        auto itPredict = predictPts.find(id);
        if (itPredict != predictPts.end())
        {
            Eigen::Vector2d tmp_uv;
            m_camera[0]->spaceToPlane(itPredict->second, tmp_uv);
            predict_pts.push_back(cv::Point2f(tmp_uv.x(), tmp_uv.y()));
            predict_pts_debug.push_back(cv::Point2f(tmp_uv.x(), tmp_uv.y()));
        }
        else
            predict_pts.push_back(prev_pts[i]);
    }
}

void FeatureTracker::removeOutliers(set<int> &removePtsIds)
{
    vector<uchar> status;
    status.reserve(ids.size());
    for (size_t i = 0; i < ids.size(); i++)
    {
        if (removePtsIds.find(ids[i]) != removePtsIds.end())
            status.push_back(0);
        else
            status.push_back(1);
    }

    reduceVector(prev_pts, status);
    reduceVector(ids, status);
    reduceVector(track_cnt, status);
}

cv::Mat FeatureTracker::getTrackImage()
{
    return imTrack;
}
