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

#include "projectionTwoFrameOneCamFactor.h"

namespace
{
// Exact M * skew(v) without constructing 3x3 skew matrix (row_r(M * [v]_x) = row_r(M) x v)
inline void mulPosSkew(const Eigen::Matrix<double, 2, 3> &M, const Eigen::Vector3d &v,
                       Eigen::Matrix<double, 2, 3> &out)
{
    const double vx = v(0), vy = v(1), vz = v(2);
    out(0, 0) = M(0, 1) * vz - M(0, 2) * vy;
    out(0, 1) = M(0, 2) * vx - M(0, 0) * vz;
    out(0, 2) = M(0, 0) * vy - M(0, 1) * vx;
    out(1, 0) = M(1, 1) * vz - M(1, 2) * vy;
    out(1, 1) = M(1, 2) * vx - M(1, 0) * vz;
    out(1, 2) = M(1, 0) * vy - M(1, 1) * vx;
}

inline void mulNegSkew(const Eigen::Matrix<double, 2, 3> &M, const Eigen::Vector3d &v,
                       Eigen::Matrix<double, 2, 3> &out)
{
    const double vx = v(0), vy = v(1), vz = v(2);
    out(0, 0) = M(0, 2) * vy - M(0, 1) * vz;
    out(0, 1) = M(0, 0) * vz - M(0, 2) * vx;
    out(0, 2) = M(0, 1) * vx - M(0, 0) * vy;
    out(1, 0) = M(1, 2) * vy - M(1, 1) * vz;
    out(1, 1) = M(1, 0) * vz - M(1, 2) * vx;
    out(1, 2) = M(1, 1) * vx - M(1, 0) * vy;
}
} // namespace

Eigen::Matrix2d ProjectionTwoFrameOneCamFactor::sqrt_info;
double ProjectionTwoFrameOneCamFactor::sum_t;

ProjectionTwoFrameOneCamFactor::ProjectionTwoFrameOneCamFactor(const Eigen::Vector3d &_pts_i, const Eigen::Vector3d &_pts_j,
                                       const Eigen::Vector2d &_velocity_i, const Eigen::Vector2d &_velocity_j,
                                       const double _td_i, const double _td_j) :
                                       pts_i(_pts_i), pts_j(_pts_j),
                                       td_i(_td_i), td_j(_td_j)
{
    velocity_i.x() = _velocity_i.x();
    velocity_i.y() = _velocity_i.y();
    velocity_i.z() = 0;
    velocity_j.x() = _velocity_j.x();
    velocity_j.y() = _velocity_j.y();
    velocity_j.z() = 0;

#ifdef UNIT_SPHERE_ERROR
    Eigen::Vector3d b1, b2;
    Eigen::Vector3d a = pts_j.normalized();
    Eigen::Vector3d tmp(0, 0, 1);
    if(a == tmp)
        tmp << 1, 0, 0;
    b1 = (tmp - a * (a.transpose() * tmp)).normalized();
    b2 = a.cross(b1);
    tangent_base.block<1, 3>(0, 0) = b1.transpose();
    tangent_base.block<1, 3>(1, 0) = b2.transpose();
#endif
}

bool ProjectionTwoFrameOneCamFactor::Evaluate(double const *const *parameters, double *residuals, double **jacobians) const
{
    const Eigen::Vector3d Pi(parameters[0][0], parameters[0][1], parameters[0][2]);
    const Eigen::Quaterniond Qi(parameters[0][6], parameters[0][3], parameters[0][4], parameters[0][5]);

    const Eigen::Vector3d Pj(parameters[1][0], parameters[1][1], parameters[1][2]);
    const Eigen::Quaterniond Qj(parameters[1][6], parameters[1][3], parameters[1][4], parameters[1][5]);

    const Eigen::Vector3d tic(parameters[2][0], parameters[2][1], parameters[2][2]);
    const Eigen::Quaterniond qic(parameters[2][6], parameters[2][3], parameters[2][4], parameters[2][5]);

    const double inv_dep_i = parameters[3][0];
    const double td = parameters[4][0];

    const Eigen::Vector3d pts_i_td = pts_i - (td - td_i) * velocity_i;
    const Eigen::Vector3d pts_j_td = pts_j - (td - td_j) * velocity_j;
    const double depth_i = 1.0 / inv_dep_i;
    const Eigen::Vector3d pts_camera_i = pts_i_td * depth_i;
    const Eigen::Vector3d pts_imu_i = qic * pts_camera_i + tic;
    const Eigen::Vector3d pts_w = Qi * pts_imu_i + Pi;
    const Eigen::Vector3d pts_imu_j = Qj.inverse() * (pts_w - Pj);
    const Eigen::Vector3d pts_camera_j = qic.inverse() * (pts_imu_j - tic);
    Eigen::Map<Eigen::Vector2d> residual(residuals);

#ifdef UNIT_SPHERE_ERROR
    residual = tangent_base * (pts_camera_j.normalized() - pts_j_td.normalized());
#else
    const double inv_dep_j = 1.0 / pts_camera_j.z();
    residual = (pts_camera_j.head<2>() * inv_dep_j) - pts_j_td.head<2>();
#endif

    residual = sqrt_info * residual;

    if (jacobians)
    {
        const Eigen::Matrix3d Ri = Qi.toRotationMatrix();
        const Eigen::Matrix3d Rj = Qj.toRotationMatrix();
        const Eigen::Matrix3d ric = qic.toRotationMatrix();
        Eigen::Matrix<double, 2, 3> reduce;
#ifdef UNIT_SPHERE_ERROR
        double norm = pts_camera_j.norm();
        Eigen::Matrix3d norm_jaco;
        double x1 = pts_camera_j(0), x2 = pts_camera_j(1), x3 = pts_camera_j(2);
        double inv_norm = 1.0 / norm;
        double inv_norm3 = inv_norm * inv_norm * inv_norm;
        norm_jaco << inv_norm - x1 * x1 * inv_norm3, -x1 * x2 * inv_norm3, -x1 * x3 * inv_norm3,
                     -x1 * x2 * inv_norm3, inv_norm - x2 * x2 * inv_norm3, -x2 * x3 * inv_norm3,
                     -x1 * x3 * inv_norm3, -x2 * x3 * inv_norm3, inv_norm - x3 * x3 * inv_norm3;
        reduce = tangent_base * norm_jaco;
#else
        const double inv_dep_j2 = inv_dep_j * inv_dep_j;
        reduce << inv_dep_j, 0.0, -pts_camera_j(0) * inv_dep_j2,
                  0.0, inv_dep_j, -pts_camera_j(1) * inv_dep_j2;
#endif
        reduce = sqrt_info * reduce;

        // Shared matrix subexpressions (exact CSE, eliminates redundant 3x3 multiplies)
        const Eigen::Matrix<double, 2, 3> reduce_ricT = reduce * ric.transpose();
        const Eigen::Matrix<double, 2, 3> reduce_ricT_RjT = reduce_ricT * Rj.transpose();
        const Eigen::Matrix<double, 2, 3> reduce_ricT_RjT_Ri = reduce_ricT_RjT * Ri;
        const Eigen::Matrix<double, 2, 3> reduce_chain = reduce_ricT_RjT_Ri * ric;

        if (jacobians[0])
        {
            Eigen::Map<Eigen::Matrix<double, 2, 7, Eigen::RowMajor>> jacobian_pose_i(jacobians[0]);
            jacobian_pose_i.leftCols<3>() = reduce_ricT_RjT;
            Eigen::Matrix<double, 2, 3> jr;
            mulNegSkew(reduce_ricT_RjT_Ri, pts_imu_i, jr);
            jacobian_pose_i.middleCols<3>(3) = jr;
            jacobian_pose_i.rightCols<1>().setZero();
        }

        if (jacobians[1])
        {
            Eigen::Map<Eigen::Matrix<double, 2, 7, Eigen::RowMajor>> jacobian_pose_j(jacobians[1]);
            jacobian_pose_j.leftCols<3>() = -reduce_ricT_RjT;
            Eigen::Matrix<double, 2, 3> jr;
            mulPosSkew(reduce_ricT, pts_imu_j, jr);
            jacobian_pose_j.middleCols<3>(3) = jr;
            jacobian_pose_j.rightCols<1>().setZero();
        }

        if (jacobians[2])
        {
            Eigen::Map<Eigen::Matrix<double, 2, 7, Eigen::RowMajor>> jacobian_ex_pose(jacobians[2]);
            jacobian_ex_pose.leftCols<3>() = reduce_ricT_RjT_Ri - reduce_ricT;
            const Eigen::Matrix3d tmp_r = ric.transpose() * Rj.transpose() * Ri * ric;
            const Eigen::Matrix3d jaco_ex_r =
                -tmp_r * Utility::skewSymmetric(pts_camera_i) +
                Utility::skewSymmetric(tmp_r * pts_camera_i) +
                Utility::skewSymmetric(ric.transpose() * (Rj.transpose() * (Ri * tic + Pi - Pj) - tic));
            jacobian_ex_pose.middleCols<3>(3) = reduce * jaco_ex_r;
            jacobian_ex_pose.rightCols<1>().setZero();
        }

        if (jacobians[3])
        {
            Eigen::Map<Eigen::Vector2d> jacobian_feature(jacobians[3]);
            jacobian_feature = reduce_chain * pts_i_td * (-depth_i * depth_i);
        }

        if (jacobians[4])
        {
            Eigen::Map<Eigen::Vector2d> jacobian_td(jacobians[4]);
            jacobian_td = reduce_chain * velocity_i * (-depth_i) + sqrt_info * velocity_j.head<2>();
        }
    }

    return true;
}

void ProjectionTwoFrameOneCamFactor::check(double **parameters)
{
    double *res = new double[2];
    double **jaco = new double *[5];
    jaco[0] = new double[2 * 7];
    jaco[1] = new double[2 * 7];
    jaco[2] = new double[2 * 7];
    jaco[3] = new double[2 * 1];
    jaco[4] = new double[2 * 1];
    Evaluate(parameters, res, jaco);
    puts("check begins");
    puts("my");
    std::cout << Eigen::Map<Eigen::Matrix<double, 2, 1>>(res).transpose() << std::endl << std::endl;
    std::cout << Eigen::Map<Eigen::Matrix<double, 2, 7, Eigen::RowMajor>>(jaco[0]) << std::endl << std::endl;
    std::cout << Eigen::Map<Eigen::Matrix<double, 2, 7, Eigen::RowMajor>>(jaco[1]) << std::endl << std::endl;
    std::cout << Eigen::Map<Eigen::Matrix<double, 2, 7, Eigen::RowMajor>>(jaco[2]) << std::endl << std::endl;
    std::cout << Eigen::Map<Eigen::Vector2d>(jaco[3]) << std::endl << std::endl;
    std::cout << Eigen::Map<Eigen::Vector2d>(jaco[4]) << std::endl << std::endl;
    delete[] res;
    for (int i = 0; i < 5; ++i) delete[] jaco[i];
    delete[] jaco;
}
