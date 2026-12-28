#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include "featureTracker/fast_pyrlk_neon.h"

int main(int argc, char **argv)
{
    cv::Mat img0, img1;
    if (argc >= 3)
    {
        img0 = cv::imread(argv[1], cv::IMREAD_GRAYSCALE);
        img1 = cv::imread(argv[2], cv::IMREAD_GRAYSCALE);
    }
    if (img0.empty() || img1.empty())
    {
        // Synthetic textured 640x480 pair shifted by (3.4, -2.1) px for standalone ctest
        img0.create(480, 640, CV_8UC1);
        img1.create(480, 640, CV_8UC1);
        auto synth = [](double x, double y) -> uint8_t {
            double v = 128.0 + 45.0 * std::sin(x * 0.11) * std::cos(y * 0.13)
                             + 35.0 * std::cos((x + y) * 0.19)
                             + 25.0 * std::sin((x - 0.7 * y) * 0.27);
            int iv = static_cast<int>(std::round(v));
            return static_cast<uint8_t>(std::max(0, std::min(255, iv)));
        };
        for (int y = 0; y < 480; ++y)
        {
            uint8_t *r0 = img0.ptr<uint8_t>(y);
            uint8_t *r1 = img1.ptr<uint8_t>(y);
            for (int x = 0; x < 640; ++x)
            {
                r0[x] = synth(static_cast<double>(x), static_cast<double>(y));
                r1[x] = synth(static_cast<double>(x) - 3.4, static_cast<double>(y) + 2.1);
            }
        }
    }

    std::vector<cv::Point2f> pts0;
    cv::goodFeaturesToTrack(img0, pts0, 150, 0.01, 30);

    std::vector<cv::Mat> pyr0, pyr1;
    cv::buildOpticalFlowPyramid(img0, pyr0, cv::Size(21, 21), 3, true, cv::BORDER_REFLECT_101, cv::BORDER_CONSTANT, false);
    cv::buildOpticalFlowPyramid(img1, pyr1, cv::Size(21, 21), 3, true, cv::BORDER_REFLECT_101, cv::BORDER_CONSTANT, false);

    std::vector<cv::Point2f> cv_pts1, neon_pts1;
    std::vector<uchar> cv_st, neon_st;
    std::vector<float> err;

    // Test 1T OpenCV vs 1T FastPyrLKNeon
    cv::setNumThreads(1);
    const int iters = 30;

    cv::calcOpticalFlowPyrLK(pyr0, pyr1, pts0, cv_pts1, cv_st, err, cv::Size(21, 21), 3);
    vins_frontend::FastPyrLKNeon::calcOpticalFlowPyrLK(pyr0, pyr1, pts0, neon_pts1, neon_st, 3);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i)
        cv::calcOpticalFlowPyrLK(pyr0, pyr1, pts0, cv_pts1, cv_st, err, cv::Size(21, 21), 3);
    auto t1 = std::chrono::steady_clock::now();
    double cv_1t_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

    auto t2 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i)
        vins_frontend::FastPyrLKNeon::calcOpticalFlowPyrLK(pyr0, pyr1, pts0, neon_pts1, neon_st, 3);
    auto t3 = std::chrono::steady_clock::now();
    double neon_1t_ms = std::chrono::duration<double, std::milli>(t3 - t2).count() / iters;

    // Also test 2T OpenCV
    cv::setNumThreads(2);
    auto t4 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i)
        cv::calcOpticalFlowPyrLK(pyr0, pyr1, pts0, cv_pts1, cv_st, err, cv::Size(21, 21), 3);
    auto t5 = std::chrono::steady_clock::now();
    double cv_2t_ms = std::chrono::duration<double, std::milli>(t5 - t4).count() / iters;

    std::vector<double> diffs;
    int both_ok = 0, st_match = 0;
    for (size_t i = 0; i < pts0.size(); ++i)
    {
        if (cv_st[i] == neon_st[i]) ++st_match;
        if (cv_st[i] && neon_st[i])
        {
            ++both_ok;
            diffs.push_back(std::hypot(cv_pts1[i].x - neon_pts1[i].x, cv_pts1[i].y - neon_pts1[i].y));
        }
    }
    std::sort(diffs.begin(), diffs.end());
    double med = diffs.empty() ? 0.0 : diffs[diffs.size() / 2];
    double p95 = diffs.empty() ? 0.0 : diffs[static_cast<size_t>(diffs.size() * 0.95)];
    double mx = diffs.empty() ? 0.0 : diffs.back();

    std::printf("pts=%zu | CV-1T: %.2f ms | CV-2T: %.2f ms | FastPyrLKNeon-1T: %.2f ms (%.2fx vs CV-1T) | st_match=%d/%zu | err med=%.5f p95=%.5f max=%.5f px\n",
                pts0.size(), cv_1t_ms, cv_2t_ms, neon_1t_ms, cv_1t_ms / std::max(1e-6, neon_1t_ms),
                st_match, pts0.size(), med, p95, mx);
    return (med < 0.05 && p95 < 0.20) ? 0 : 1;
}
