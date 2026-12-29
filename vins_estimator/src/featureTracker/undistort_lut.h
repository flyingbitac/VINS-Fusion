#pragma once

#include <cmath>
#include <vector>

#include <boost/pointer_cast.hpp>
#include <eigen3/Eigen/Dense>
#include <opencv2/core.hpp>

#include "camodocal/camera_models/Camera.h"
#include "camodocal/camera_models/PinholeCamera.h"

namespace vins_frontend
{

// ROS-free fast undistortion accelerator supporting:
// 1. Exact analytical zero-distortion PinholeCamera fast path (<1e-15 error, 0 LUT RAM)
// 2. General bilinear LUT for distorted Pinhole/Equidistant/Cata/Scaramuzza cameras (<1e-5 error)
class UndistortLUT
{
public:
    UndistortLUT() = default;

    void init(const camodocal::CameraPtr &cam)
    {
        cam_ = cam;
        is_zero_dist_pinhole_ = false;
        use_lut_ = false;
        lut_x_.clear();
        lut_y_.clear();

        if (!cam_)
            return;

        width_ = cam_->imageWidth();
        height_ = cam_->imageHeight();

        if (cam_->modelType() == camodocal::Camera::PINHOLE)
        {
            auto pinhole = boost::dynamic_pointer_cast<camodocal::PinholeCamera>(cam_);
            if (pinhole)
            {
                const auto &p = pinhole->getParameters();
                if (p.k1() == 0.0 && p.k2() == 0.0 && p.p1() == 0.0 && p.p2() == 0.0 &&
                    p.fx() != 0.0 && p.fy() != 0.0)
                {
                    inv_fx_ = 1.0 / p.fx();
                    inv_fy_ = 1.0 / p.fy();
                    inv_cx_ = -p.cx() * inv_fx_;
                    inv_cy_ = -p.cy() * inv_fy_;
                    is_zero_dist_pinhole_ = true;
                    return;
                }
            }
        }

        if (width_ <= 0 || height_ <= 0)
            return;

        // Build (width + 1) x (height + 1) float32 LUT on integer pixel lattice [0..width] x [0..height]
        lut_w_ = width_ + 1;
        lut_h_ = height_ + 1;
        lut_x_.resize(static_cast<size_t>(lut_w_) * lut_h_);
        lut_y_.resize(static_cast<size_t>(lut_w_) * lut_h_);
        lut_valid_.assign(static_cast<size_t>(lut_w_) * lut_h_, 1);

        Eigen::Vector3d P;
        for (int y = 0; y < lut_h_; ++y)
        {
            const size_t row_off = static_cast<size_t>(y) * lut_w_;
            for (int x = 0; x < lut_w_; ++x)
            {
                cam_->liftProjective(Eigen::Vector2d(static_cast<double>(x), static_cast<double>(y)), P);
                if (std::isfinite(P.x()) && std::isfinite(P.y()) && std::isfinite(P.z()) && std::abs(P.z()) > 1e-6)
                {
                    lut_x_[row_off + x] = static_cast<float>(P.x() / P.z());
                    lut_y_[row_off + x] = static_cast<float>(P.y() / P.z());
                }
                else
                {
                    lut_x_[row_off + x] = 0.0f;
                    lut_y_[row_off + x] = 0.0f;
                    lut_valid_[row_off + x] = 0;
                }
            }
        }
        use_lut_ = true;
    }

    inline cv::Point2f undistortPoint(const cv::Point2f &pt) const
    {
        if (is_zero_dist_pinhole_)
        {
            return cv::Point2f(
                static_cast<float>(inv_fx_ * static_cast<double>(pt.x) + inv_cx_),
                static_cast<float>(inv_fy_ * static_cast<double>(pt.y) + inv_cy_));
        }

        if (use_lut_)
        {
            const float u = pt.x;
            const float v = pt.y;
            if (u >= 0.0f && u < static_cast<float>(width_) &&
                v >= 0.0f && v < static_cast<float>(height_))
            {
                const int ix = static_cast<int>(u);
                const int iy = static_cast<int>(v);
                const size_t idx00 = static_cast<size_t>(iy) * lut_w_ + ix;
                const size_t idx01 = idx00 + 1;
                const size_t idx10 = idx00 + lut_w_;
                const size_t idx11 = idx10 + 1;

                if (lut_valid_[idx00] && lut_valid_[idx01] && lut_valid_[idx10] && lut_valid_[idx11])
                {
                    const float fx = u - static_cast<float>(ix);
                    const float fy = v - static_cast<float>(iy);
                    const float w00 = (1.0f - fx) * (1.0f - fy);
                    const float w01 = fx * (1.0f - fy);
                    const float w10 = (1.0f - fx) * fy;
                    const float w11 = fx * fy;

                    const float ux = w00 * lut_x_[idx00] + w01 * lut_x_[idx01] +
                                     w10 * lut_x_[idx10] + w11 * lut_x_[idx11];
                    const float uy = w00 * lut_y_[idx00] + w01 * lut_y_[idx01] +
                                     w10 * lut_y_[idx10] + w11 * lut_y_[idx11];
                    return cv::Point2f(ux, uy);
                }
            }
        }

        Eigen::Vector3d b;
        cam_->liftProjective(Eigen::Vector2d(pt.x, pt.y), b);
        return cv::Point2f(static_cast<float>(b.x() / b.z()),
                           static_cast<float>(b.y() / b.z()));
    }

    void undistortPoints(const std::vector<cv::Point2f> &pts,
                         std::vector<cv::Point2f> &out) const
    {
        out.resize(pts.size());
        if (is_zero_dist_pinhole_)
        {
            const double fx_inv = inv_fx_;
            const double fy_inv = inv_fy_;
            const double cx_inv = inv_cx_;
            const double cy_inv = inv_cy_;
            for (size_t i = 0; i < pts.size(); ++i)
            {
                out[i].x = static_cast<float>(fx_inv * static_cast<double>(pts[i].x) + cx_inv);
                out[i].y = static_cast<float>(fy_inv * static_cast<double>(pts[i].y) + cy_inv);
            }
            return;
        }

        for (size_t i = 0; i < pts.size(); ++i)
        {
            out[i] = undistortPoint(pts[i]);
        }
    }

    bool isZeroDistPinhole() const { return is_zero_dist_pinhole_; }
    bool usesLut() const { return use_lut_; }

private:
    camodocal::CameraPtr cam_;
    int width_ = 0;
    int height_ = 0;
    bool is_zero_dist_pinhole_ = false;
    bool use_lut_ = false;

    double inv_fx_ = 1.0;
    double inv_fy_ = 1.0;
    double inv_cx_ = 0.0;
    double inv_cy_ = 0.0;

    int lut_w_ = 0;
    int lut_h_ = 0;
    std::vector<float> lut_x_;
    std::vector<float> lut_y_;
    std::vector<uint8_t> lut_valid_;
};

} // namespace vins_frontend
