#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>

#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>

#include "featureTracker/fast_gftt_neon.h"

int main(int argc, char **argv)
{
    cv::Mat img;
    if (argc >= 2)
    {
        img = cv::imread(argv[1], cv::IMREAD_GRAYSCALE);
    }
    if (img.empty())
    {
        // Synthetic textured 640x480 image with checkerboard + sinusoids + noise
        img.create(480, 640, CV_8UC1);
        for (int y = 0; y < 480; ++y)
        {
            uint8_t *row = img.ptr<uint8_t>(y);
            for (int x = 0; x < 640; ++x)
            {
                int v = ((x / 16 + y / 16) % 2) ? 200 : 40;
                v += static_cast<int>(25.0 * std::sin(x * 0.13) * std::cos(y * 0.17));
                v += ((x * 73 + y * 137) & 31) - 16;
                row[x] = static_cast<uint8_t>(std::max(0, std::min(255, v)));
            }
        }
    }

    const int max_corners = 150;
    const double quality = 0.01;
    const double min_dist = 30.0;

    cv::Mat mask(img.rows, img.cols, CV_8UC1, cv::Scalar(255));
    std::vector<cv::Point2f> cv_pts, neon_pts;

    // Warmup
    cv::goodFeaturesToTrack(img, cv_pts, max_corners, quality, min_dist, mask);
    vins_frontend::FastGfttNeon fast;
    fast.detectWithMask(img, mask, max_corners, quality, min_dist, neon_pts);

    const int iters = 30;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i)
        cv::goodFeaturesToTrack(img, cv_pts, max_corners, quality, min_dist, mask);
    auto t1 = std::chrono::steady_clock::now();
    double cv_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

    auto t2 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i)
        fast.detectWithMask(img, mask, max_corners, quality, min_dist, neon_pts);
    auto t3 = std::chrono::steady_clock::now();
    double neon_ms = std::chrono::duration<double, std::milli>(t3 - t2).count() / iters;

    int exact0 = 0, within1 = 0;
    for (const auto &p : cv_pts)
    {
        double best = 1e9;
        for (const auto &q : neon_pts)
        {
            double d = std::hypot(p.x - q.x, p.y - q.y);
            if (d < best) best = d;
        }
        if (best == 0.0) ++exact0;
        if (best <= 1.5) ++within1;
    }

    std::printf("OpenCV GFTT: %.2f ms (%zu pts) | FastGfttNeon: %.2f ms (%zu pts) | speedup=%.2fx | exact0=%d/%zu (%.1f%%) within1.5px=%d/%zu (%.1f%%)\n",
                cv_ms, cv_pts.size(), neon_ms, neon_pts.size(), cv_ms / std::max(1e-6, neon_ms),
                exact0, cv_pts.size(), 100.0 * exact0 / std::max<size_t>(1, cv_pts.size()),
                within1, cv_pts.size(), 100.0 * within1 / std::max<size_t>(1, cv_pts.size()));
    return (cv_pts.size() > 0 && exact0 >= static_cast<int>(0.90 * cv_pts.size())) ? 0 : 1;
}
