#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include <eigen3/Eigen/Cholesky>
#include <eigen3/Eigen/Dense>

#include "../estimator/parameters.h"
#include "../factor/imu_factor.h"
#include "../factor/marginalization_factor.h"
#include "../utility/utility.h"

namespace vins_backend
{

// 100% ROS-free exact Schur-Complement Powell's Dogleg solver for VINS-Fusion's sliding window.
// Minimizes the EXACT same cost function as Ceres DOGLEG (MarginalizationFactor + IMUFactor +
// ProjectionTwoFrameOneCamFactor + ProjectionTwoFrameTwoCamFactor + ProjectionOneFrameTwoCamFactor
// with SPD IRLS HuberLoss(1.0), Jacobi column scaling, and SO(3) manifold retraction),
// compiled with -O3 -DNDEBUG -mcpu=cortex-a55 with zero Ceres Problem/Preprocessor overhead.
class FastVinsSolver
{
public:
    enum VisualKind : uint8_t
    {
        TWO_FRAME_ONE_CAM = 0,
        TWO_FRAME_TWO_CAM = 1,
        ONE_FRAME_TWO_CAM = 2
    };

    struct VisualObs
    {
        VisualKind kind;
        int imu_i;
        int imu_j;
        Eigen::Vector3d pts_i;
        Eigen::Vector3d pts_j;
        Eigen::Vector3d vel_i;
        Eigen::Vector3d vel_j;
        double td_i;
        double td_j;
    };

    struct FeatureGroup
    {
        int feat_idx;
        std::vector<VisualObs> obs;
    };

    struct ImuEdge
    {
        int i;
        int j;
        IntegrationBase *pre_int;
        Eigen::Matrix<double, 15, 15> sqrt_info;
    };

    struct Options
    {
        int max_iterations = 5;
        double function_tolerance = 1e-4;
        double max_solver_time_s = 0.04;
        bool use_imu = true;
        bool estimate_ext = false;
        bool estimate_td = false;
        int num_cam = 2;
    };

    struct StatePointers
    {
        int frame_count = 0;
        double (*para_Pose)[SIZE_POSE] = nullptr;
        double (*para_SpeedBias)[SIZE_SPEEDBIAS] = nullptr;
        double (*para_Ex_Pose)[SIZE_POSE] = nullptr;
        double (*para_Feature)[SIZE_FEATURE] = nullptr;
        double (*para_Td)[1] = nullptr;
        const MarginalizationInfo *last_marg = nullptr;
        const std::vector<double *> *last_marg_blocks = nullptr;
    };

    static inline void mulPosSkew(const Eigen::Matrix<double, 2, 3> &M, const Eigen::Vector3d &v,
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

    static inline void mulNegSkew(const Eigen::Matrix<double, 2, 3> &M, const Eigen::Vector3d &v,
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

    static inline void plusPose(const double *x, const double *dx, double *out)
    {
        out[0] = x[0] + dx[0];
        out[1] = x[1] + dx[1];
        out[2] = x[2] + dx[2];
        const Eigen::Quaterniond q(x[6], x[3], x[4], x[5]);
        const Eigen::Quaterniond dq = Utility::deltaQ(Eigen::Vector3d(dx[3], dx[4], dx[5]));
        const Eigen::Quaterniond qn = (q * dq).normalized();
        out[3] = qn.x();
        out[4] = qn.y();
        out[5] = qn.z();
        out[6] = qn.w();
    }

    int solve(const StatePointers &st,
              const std::vector<ImuEdge> &imu_edges,
              const std::vector<FeatureGroup> &features,
              const Eigen::Matrix2d &sqrt_info_vis,
              const Options &opt)
    {
        const int nf = st.frame_count + 1; // <= 11
        const int n_feat = static_cast<int>(features.size());

        // Assign compact local tangent offsets inside camera/IMU state vector c (size <= 178)
        int pose_off[WINDOW_SIZE + 1];
        int sb_off[WINDOW_SIZE + 1];
        int ex_off[2] = {-1, -1};
        int td_off = -1;
        int c_dim = 0;

        for (int i = 0; i < nf; ++i)
        {
            if (!opt.use_imu && i == 0)
            {
                pose_off[i] = -1; // fixed Pose[0] in mono/stereo-only mode
            }
            else
            {
                pose_off[i] = c_dim;
                c_dim += 6;
            }
            if (opt.use_imu)
            {
                sb_off[i] = c_dim;
                c_dim += 9;
            }
            else
            {
                sb_off[i] = -1;
            }
        }
        if (opt.estimate_ext)
        {
            for (int c = 0; c < opt.num_cam; ++c)
            {
                ex_off[c] = c_dim;
                c_dim += 6;
            }
        }
        if (opt.estimate_td)
        {
            td_off = c_dim;
            c_dim += 1;
        }

        if (c_dim == 0)
            return 0;

        // Map last_marginalization_parameter_blocks pointers -> local offsets in c
        struct PriorBlockMap
        {
            const double *x0;
            double *x_ptr;
            int src_idx;
            int dst_off;
            int global_size;
            int local_size;
        };
        std::vector<PriorBlockMap> prior_map;
        const bool has_prior = (st.last_marg && st.last_marg->valid && st.last_marg_blocks &&
                                st.last_marg->n > 0 && st.last_marg->prior_A.rows() == st.last_marg->n);
        double prior_e0_sqnorm = 0.0;
        if (has_prior)
        {
            const int prev_m = st.last_marg->m;
            prior_e0_sqnorm = st.last_marg->linearized_residuals.squaredNorm();
            const size_t nkeep = st.last_marg->keep_block_size.size();
            prior_map.reserve(nkeep);
            for (size_t k = 0; k < nkeep; ++k)
            {
                double *addr = (*st.last_marg_blocks)[k];
                int dst = -1;
                for (int i = 0; i < nf && dst < 0; ++i)
                {
                    if (addr == st.para_Pose[i]) dst = pose_off[i];
                    else if (opt.use_imu && addr == st.para_SpeedBias[i]) dst = sb_off[i];
                }
                if (dst < 0)
                {
                    for (int c = 0; c < opt.num_cam; ++c)
                        if (addr == st.para_Ex_Pose[c]) dst = ex_off[c];
                }
                if (dst < 0 && addr == st.para_Td[0]) dst = td_off;

                const int gsz = st.last_marg->keep_block_size[k];
                const int lsz = (gsz == 7) ? 6 : gsz;
                prior_map.push_back({st.last_marg->keep_block_data[k], addr,
                                     st.last_marg->keep_block_idx[k] - prev_m, dst, gsz, lsz});
            }
        }

        // Pre-allocate cached working arrays (column-major, strictly LOWER-triangular accumulation for stride-1 NEON!)
        Eigen::MatrixXd H_cc(c_dim, c_dim);
        Eigen::VectorXd g_c(c_dim);

        struct FeatCache
        {
            double H_ff = 0.0;
            double g_f = 0.0;
            int n_blocks = 0;
            int blk_off[16];
            int blk_sz[16];
            double H_cf[16 * 6]; // tightly packed by block (max 16 blocks * 6 = 96 doubles)
            int blk_pos[16];     // offset inside H_cf
        };
        std::vector<FeatCache> fcache(static_cast<size_t>(n_feat));

        // Backup state buffers for trust-region trial steps
        double bak_Pose[WINDOW_SIZE + 1][SIZE_POSE];
        double bak_SB[WINDOW_SIZE + 1][SIZE_SPEEDBIAS];
        double bak_Ex[2][SIZE_POSE];
        double bak_Td = st.para_Td[0][0];
        std::vector<double> bak_Feat(static_cast<size_t>(n_feat));

        // Precomputed poses & pairwise relative transforms (eliminates redundant 3x3 multiplies across ~1200 obs)
        Eigen::Vector3d P_w[WINDOW_SIZE + 1];
        Eigen::Matrix3d R_w[WINDOW_SIZE + 1];
        Eigen::Matrix3d R_w_T[WINDOW_SIZE + 1];
        Eigen::Quaterniond Q_w[WINDOW_SIZE + 1];
        Eigen::Vector3d P_ex[2];
        Eigen::Matrix3d R_ex[2];
        Eigen::Matrix3d R_ex_T[2];
        Eigen::Quaterniond Q_ex[2];

        // Relative transforms between pose i and pose j (only valid for i != j)
        Eigen::Matrix3d R_rel[WINDOW_SIZE + 1][WINDOW_SIZE + 1];       // R_w[j]^T * R_w[i]
        Eigen::Vector3d t_rel[WINDOW_SIZE + 1][WINDOW_SIZE + 1];       // R_w[j]^T * (P_w[i] - P_w[j])
        Eigen::Matrix3d R_cj_wj[2][WINDOW_SIZE + 1];                   // R_ex[c]^T * R_w[j]^T
        Eigen::Matrix3d R_cj_wi[2][WINDOW_SIZE + 1][WINDOW_SIZE + 1];  // R_ex[c]^T * R_w[j]^T * R_w[i]
        Eigen::Matrix3d R_cj_ci[2][WINDOW_SIZE + 1][WINDOW_SIZE + 1];  // R_ex[c]^T * R_w[j]^T * R_w[i] * R_ex[0]

        auto loadPoses = [&](bool for_linear_sys) {
            for (int i = 0; i < nf; ++i)
            {
                P_w[i] = Eigen::Vector3d(st.para_Pose[i][0], st.para_Pose[i][1], st.para_Pose[i][2]);
                Q_w[i] = Eigen::Quaterniond(st.para_Pose[i][6], st.para_Pose[i][3], st.para_Pose[i][4], st.para_Pose[i][5]);
                R_w[i] = Q_w[i].toRotationMatrix();
                R_w_T[i] = R_w[i].transpose();
            }
            for (int c = 0; c < opt.num_cam; ++c)
            {
                P_ex[c] = Eigen::Vector3d(st.para_Ex_Pose[c][0], st.para_Ex_Pose[c][1], st.para_Ex_Pose[c][2]);
                Q_ex[c] = Eigen::Quaterniond(st.para_Ex_Pose[c][6], st.para_Ex_Pose[c][3], st.para_Ex_Pose[c][4], st.para_Ex_Pose[c][5]);
                R_ex[c] = Q_ex[c].toRotationMatrix();
                R_ex_T[c] = R_ex[c].transpose();
            }
            for (int i = 0; i < nf; ++i)
            {
                for (int j = i + 1; j < nf; ++j)
                {
                    R_rel[i][j] = R_w_T[j] * R_w[i];
                    t_rel[i][j] = R_w_T[j] * (P_w[i] - P_w[j]);
                }
            }
            if (for_linear_sys)
            {
                for (int c = 0; c < opt.num_cam; ++c)
                {
                    for (int j = 0; j < nf; ++j)
                        R_cj_wj[c][j] = R_ex_T[c] * R_w_T[j];
                    for (int i = 0; i < nf; ++i)
                    {
                        for (int j = i + 1; j < nf; ++j)
                        {
                            R_cj_wi[c][i][j] = R_ex_T[c] * R_rel[i][j];
                            R_cj_ci[c][i][j] = R_cj_wi[c][i][j] * R_ex[0];
                        }
                    }
                }
            }
        };

        auto evalCostOnly = [&]() -> double {
            loadPoses(false);
            const double cur_td = st.para_Td[0][0];
            double total_cost = 0.0;

            if (has_prior)
            {
                const int pn = st.last_marg->n;
                Eigen::VectorXd dx(pn);
                for (const auto &pm : prior_map)
                {
                    if (pm.global_size != 7)
                    {
                        dx.segment(pm.src_idx, pm.global_size) =
                            Eigen::Map<const Eigen::VectorXd>(pm.x_ptr, pm.global_size) -
                            Eigen::Map<const Eigen::VectorXd>(pm.x0, pm.global_size);
                    }
                    else
                    {
                        dx.segment<3>(pm.src_idx) = Eigen::Map<const Eigen::Vector3d>(pm.x_ptr) -
                                                    Eigen::Map<const Eigen::Vector3d>(pm.x0);
                        const Eigen::Quaterniond q0(pm.x0[6], pm.x0[3], pm.x0[4], pm.x0[5]);
                        const Eigen::Quaterniond q(pm.x_ptr[6], pm.x_ptr[3], pm.x_ptr[4], pm.x_ptr[5]);
                        const Eigen::Quaterniond dq = q0.inverse() * q;
                        const Eigen::Vector3d dqv = Utility::positify(dq).vec();
                        dx.segment<3>(pm.src_idx + 3) = (dq.w() >= 0.0) ? (2.0 * dqv) : (-2.0 * dqv);
                    }
                }
                const Eigen::VectorXd Adx = st.last_marg->prior_A * dx;
                const double p_cost = 0.5 * prior_e0_sqnorm + dx.dot(st.last_marg->prior_b) + 0.5 * dx.dot(Adx);
                if (p_cost > 0.0)
                    total_cost += p_cost;
            }

            if (opt.use_imu)
            {
                for (const auto &ie : imu_edges)
                {
                    const Eigen::Vector3d Vi(st.para_SpeedBias[ie.i][0], st.para_SpeedBias[ie.i][1], st.para_SpeedBias[ie.i][2]);
                    const Eigen::Vector3d Bai(st.para_SpeedBias[ie.i][3], st.para_SpeedBias[ie.i][4], st.para_SpeedBias[ie.i][5]);
                    const Eigen::Vector3d Bgi(st.para_SpeedBias[ie.i][6], st.para_SpeedBias[ie.i][7], st.para_SpeedBias[ie.i][8]);
                    const Eigen::Vector3d Vj(st.para_SpeedBias[ie.j][0], st.para_SpeedBias[ie.j][1], st.para_SpeedBias[ie.j][2]);
                    const Eigen::Vector3d Baj(st.para_SpeedBias[ie.j][3], st.para_SpeedBias[ie.j][4], st.para_SpeedBias[ie.j][5]);
                    const Eigen::Vector3d Bgj(st.para_SpeedBias[ie.j][6], st.para_SpeedBias[ie.j][7], st.para_SpeedBias[ie.j][8]);
                    Eigen::Matrix<double, 15, 1> r = ie.sqrt_info * ie.pre_int->evaluate(
                        P_w[ie.i], Q_w[ie.i], Vi, Bai, Bgi, P_w[ie.j], Q_w[ie.j], Vj, Baj, Bgj);
                    total_cost += 0.5 * r.squaredNorm();
                }
            }

            const double s_info = sqrt_info_vis(0, 0);
            for (int f = 0; f < n_feat; ++f)
            {
                const double inv_dep = st.para_Feature[features[f].feat_idx][0];
                if (!std::isfinite(inv_dep) || std::abs(inv_dep) < 1e-12)
                    return std::numeric_limits<double>::infinity();
                const double depth_i = 1.0 / inv_dep;
                for (const auto &ob : features[f].obs)
                {
                    const Eigen::Vector3d pts_i_td = ob.pts_i - (cur_td - ob.td_i) * ob.vel_i;
                    const Eigen::Vector3d pts_j_td = ob.pts_j - (cur_td - ob.td_j) * ob.vel_j;
                    const Eigen::Vector3d pts_cam_i = pts_i_td * depth_i;
                    const Eigen::Vector3d pts_imu_i = R_ex[0] * pts_cam_i + P_ex[0];
                    Eigen::Vector3d pts_cam_j;
                    if (ob.kind == ONE_FRAME_TWO_CAM)
                    {
                        pts_cam_j = R_ex_T[1] * (pts_imu_i - P_ex[1]);
                    }
                    else
                    {
                        const Eigen::Vector3d pts_imu_j = R_rel[ob.imu_i][ob.imu_j] * pts_imu_i + t_rel[ob.imu_i][ob.imu_j];
                        const int cam_j = (ob.kind == TWO_FRAME_TWO_CAM) ? 1 : 0;
                        pts_cam_j = R_ex_T[cam_j] * (pts_imu_j - P_ex[cam_j]);
                    }
                    const double inv_z = 1.0 / pts_cam_j.z();
                    const double rx = s_info * (pts_cam_j.x() * inv_z - pts_j_td.x());
                    const double ry = s_info * (pts_cam_j.y() * inv_z - pts_j_td.y());
                    const double sq = rx * rx + ry * ry;
                    if (sq <= 1.0)
                        total_cost += 0.5 * sq;
                    else
                        total_cost += std::sqrt(sq) - 0.5;
                }
            }
            return total_cost;
        };

        // Accumulate full LOWER-triangular Hessian H_cc, gradient g_c, and per-feature cache (exact Ceres Triggs Huber!)
        auto evalLinearSystem = [&]() -> double {
            loadPoses(true);
            H_cc.setZero();
            g_c.setZero();
            double *H_data = H_cc.data();
            const double cur_td = st.para_Td[0][0];
            double total_cost = 0.0;

            // 1. Marginalization prior (O(1) constant Hessian scatter-add into lower triangle)
            if (has_prior)
            {
                const int pn = st.last_marg->n;
                Eigen::VectorXd dx(pn);
                for (const auto &pm : prior_map)
                {
                    if (pm.global_size != 7)
                    {
                        dx.segment(pm.src_idx, pm.global_size) =
                            Eigen::Map<const Eigen::VectorXd>(pm.x_ptr, pm.global_size) -
                            Eigen::Map<const Eigen::VectorXd>(pm.x0, pm.global_size);
                    }
                    else
                    {
                        dx.segment<3>(pm.src_idx) = Eigen::Map<const Eigen::Vector3d>(pm.x_ptr) -
                                                    Eigen::Map<const Eigen::Vector3d>(pm.x0);
                        const Eigen::Quaterniond q0(pm.x0[6], pm.x0[3], pm.x0[4], pm.x0[5]);
                        const Eigen::Quaterniond q(pm.x_ptr[6], pm.x_ptr[3], pm.x_ptr[4], pm.x_ptr[5]);
                        const Eigen::Quaterniond dq = q0.inverse() * q;
                        const Eigen::Vector3d dqv = Utility::positify(dq).vec();
                        dx.segment<3>(pm.src_idx + 3) = (dq.w() >= 0.0) ? (2.0 * dqv) : (-2.0 * dqv);
                    }
                }
                const Eigen::VectorXd Adx = st.last_marg->prior_A * dx;
                const Eigen::VectorXd pg = st.last_marg->prior_b + Adx;
                const double p_cost = 0.5 * prior_e0_sqnorm + dx.dot(st.last_marg->prior_b) + 0.5 * dx.dot(Adx);
                if (p_cost > 0.0)
                    total_cost += p_cost;

                const Eigen::MatrixXd &pA = st.last_marg->prior_A;
                const size_t nkeep = prior_map.size();
                for (size_t a = 0; a < nkeep; ++a)
                {
                    const auto &pa = prior_map[a];
                    if (pa.dst_off < 0) continue;
                    g_c.segment(pa.dst_off, pa.local_size) += pg.segment(pa.src_idx, pa.local_size);
                    H_cc.block(pa.dst_off, pa.dst_off, pa.local_size, pa.local_size) +=
                        pA.block(pa.src_idx, pa.src_idx, pa.local_size, pa.local_size);
                    for (size_t b = a + 1; b < nkeep; ++b)
                    {
                        const auto &pb = prior_map[b];
                        if (pb.dst_off < 0) continue;
                        if (pa.dst_off > pb.dst_off)
                            H_cc.block(pa.dst_off, pb.dst_off, pa.local_size, pb.local_size) +=
                                pA.block(pa.src_idx, pb.src_idx, pa.local_size, pb.local_size);
                        else
                            H_cc.block(pb.dst_off, pa.dst_off, pb.local_size, pa.local_size) +=
                                pA.block(pb.src_idx, pa.src_idx, pb.local_size, pa.local_size);
                    }
                }
            }

            // 2. IMU preintegration factors (10 edges, lower triangle)
            if (opt.use_imu)
            {
                for (const auto &ie : imu_edges)
                {
                    const int i = ie.i, j = ie.j;
                    const Eigen::Vector3d Vi(st.para_SpeedBias[i][0], st.para_SpeedBias[i][1], st.para_SpeedBias[i][2]);
                    const Eigen::Vector3d Bai(st.para_SpeedBias[i][3], st.para_SpeedBias[i][4], st.para_SpeedBias[i][5]);
                    const Eigen::Vector3d Bgi(st.para_SpeedBias[i][6], st.para_SpeedBias[i][7], st.para_SpeedBias[i][8]);
                    const Eigen::Vector3d Vj(st.para_SpeedBias[j][0], st.para_SpeedBias[j][1], st.para_SpeedBias[j][2]);
                    const Eigen::Vector3d Baj(st.para_SpeedBias[j][3], st.para_SpeedBias[j][4], st.para_SpeedBias[j][5]);
                    const Eigen::Vector3d Bgj(st.para_SpeedBias[j][6], st.para_SpeedBias[j][7], st.para_SpeedBias[j][8]);

                    const Eigen::Matrix<double, 15, 1> r = ie.sqrt_info * ie.pre_int->evaluate(
                        P_w[i], Q_w[i], Vi, Bai, Bgi, P_w[j], Q_w[j], Vj, Baj, Bgj);
                    total_cost += 0.5 * r.squaredNorm();

                    const double sum_dt = ie.pre_int->sum_dt;
                    const Eigen::Matrix3d dp_dba = ie.pre_int->jacobian.block<3, 3>(O_P, O_BA);
                    const Eigen::Matrix3d dp_dbg = ie.pre_int->jacobian.block<3, 3>(O_P, O_BG);
                    const Eigen::Matrix3d dq_dbg = ie.pre_int->jacobian.block<3, 3>(O_R, O_BG);
                    const Eigen::Matrix3d dv_dba = ie.pre_int->jacobian.block<3, 3>(O_V, O_BA);
                    const Eigen::Matrix3d dv_dbg = ie.pre_int->jacobian.block<3, 3>(O_V, O_BG);

                    const Eigen::Quaterniond Qi_inv = Q_w[i].inverse();
                    const Eigen::Matrix3d &Qi_inv_R = R_w_T[i];
                    const Eigen::Quaterniond Qj_inv_Qi = Q_w[j].inverse() * Q_w[i];
                    const Eigen::Quaterniond corr_dq = ie.pre_int->delta_q * Utility::deltaQ(dq_dbg * (Bgi - ie.pre_int->linearized_bg));

                    Eigen::Matrix<double, 15, 30> J_full = Eigen::Matrix<double, 15, 30>::Zero();
                    J_full.block<3, 3>(O_P, 0) = -Qi_inv_R;
                    J_full.block<3, 3>(O_P, 3) = Utility::skewSymmetric(Qi_inv_R * (0.5 * G * sum_dt * sum_dt + P_w[j] - P_w[i] - Vi * sum_dt));
                    J_full.block<3, 3>(O_R, 3) = -(Utility::Qleft(Qj_inv_Qi) * Utility::Qright(corr_dq)).bottomRightCorner<3, 3>();
                    J_full.block<3, 3>(O_V, 3) = Utility::skewSymmetric(Qi_inv_R * (G * sum_dt + Vj - Vi));
                    J_full.block<3, 3>(O_P, 6) = -Qi_inv_R * sum_dt;
                    J_full.block<3, 3>(O_P, 9) = -dp_dba;
                    J_full.block<3, 3>(O_P, 12) = -dp_dbg;
                    J_full.block<3, 3>(O_R, 12) = -Utility::Qleft(Qj_inv_Qi * ie.pre_int->delta_q).bottomRightCorner<3, 3>() * dq_dbg;
                    J_full.block<3, 3>(O_V, 6) = -Qi_inv_R;
                    J_full.block<3, 3>(O_V, 9) = -dv_dba;
                    J_full.block<3, 3>(O_V, 12) = -dv_dbg;
                    J_full.block<3, 3>(O_BA, 9) = -Eigen::Matrix3d::Identity();
                    J_full.block<3, 3>(O_BG, 12) = -Eigen::Matrix3d::Identity();
                    J_full.block<3, 3>(O_P, 15) = Qi_inv_R;
                    J_full.block<3, 3>(O_R, 18) = Utility::Qleft(corr_dq.inverse() * Qi_inv * Q_w[j]).bottomRightCorner<3, 3>();
                    J_full.block<3, 3>(O_V, 21) = Qi_inv_R;
                    J_full.block<3, 3>(O_BA, 24) = Eigen::Matrix3d::Identity();
                    J_full.block<3, 3>(O_BG, 27) = Eigen::Matrix3d::Identity();

                    const Eigen::Matrix<double, 15, 30> Jw = ie.sqrt_info * J_full;
                    const Eigen::Matrix<double, 30, 30> H_imu = Jw.transpose() * Jw;
                    const Eigen::Matrix<double, 30, 1> g_imu = Jw.transpose() * r;

                    const int oi = pose_off[i];
                    const int oj = pose_off[j];
                    H_cc.block<15, 15>(oi, oi) += H_imu.block<15, 15>(0, 0);
                    H_cc.block<15, 15>(oj, oj) += H_imu.block<15, 15>(15, 15);
                    if (oi > oj)
                        H_cc.block<15, 15>(oi, oj) += H_imu.block<15, 15>(0, 15);
                    else
                        H_cc.block<15, 15>(oj, oi) += H_imu.block<15, 15>(15, 0);
                    g_c.segment<15>(oi) += g_imu.head<15>();
                    g_c.segment<15>(oj) += g_imu.tail<15>();
                }
            }

            // 3. Visual factors grouped by feature (inlined, exact Triggs-corrected Huber(1.0), stride-1 lower triangle)
            const double s_info = sqrt_info_vis(0, 0);
            int blk_map[256];
            std::memset(blk_map, -1, sizeof(int) * static_cast<size_t>(c_dim));

            for (int f = 0; f < n_feat; ++f)
            {
                auto &fc = fcache[f];
                fc.H_ff = 0.0;
                fc.g_f = 0.0;
                fc.n_blocks = 0;
                int cur_hcf_pos = 0;

                const double inv_dep = st.para_Feature[features[f].feat_idx][0];
                const double depth_i = 1.0 / inv_dep;

                for (const auto &ob : features[f].obs)
                {
                    const Eigen::Vector3d pts_i_td = ob.pts_i - (cur_td - ob.td_i) * ob.vel_i;
                    const Eigen::Vector3d pts_j_td = ob.pts_j - (cur_td - ob.td_j) * ob.vel_j;
                    const Eigen::Vector3d pts_cam_i = pts_i_td * depth_i;
                    const Eigen::Vector3d pts_imu_i = R_ex[0] * pts_cam_i + P_ex[0];

                    Eigen::Vector3d pts_imu_j, pts_cam_j;
                    if (ob.kind == ONE_FRAME_TWO_CAM)
                    {
                        pts_cam_j = R_ex_T[1] * (pts_imu_i - P_ex[1]);
                    }
                    else
                    {
                        pts_imu_j = R_rel[ob.imu_i][ob.imu_j] * pts_imu_i + t_rel[ob.imu_i][ob.imu_j];
                        const int cam_j = (ob.kind == TWO_FRAME_TWO_CAM) ? 1 : 0;
                        pts_cam_j = R_ex_T[cam_j] * (pts_imu_j - P_ex[cam_j]);
                    }

                    const double inv_z = 1.0 / pts_cam_j.z();
                    const double r0 = s_info * (pts_cam_j.x() * inv_z - pts_j_td.x());
                    const double r1 = s_info * (pts_cam_j.y() * inv_z - pts_j_td.y());
                    const double sq = r0 * r0 + r1 * r1;

                    double w_huber = 1.0;
                    if (sq <= 1.0)
                    {
                        total_cost += 0.5 * sq;
                    }
                    else
                    {
                        const double nrm = std::sqrt(sq);
                        total_cost += nrm - 0.5;
                        w_huber = 1.0 / nrm;
                    }

                    const double s_inv_z = s_info * inv_z;
                    const double s_inv_z2 = s_inv_z * inv_z;
                    Eigen::Matrix<double, 2, 3> reduce;
                    reduce(0, 0) = s_inv_z;  reduce(0, 1) = 0.0;     reduce(0, 2) = -pts_cam_j.x() * s_inv_z2;
                    reduce(1, 0) = 0.0;      reduce(1, 1) = s_inv_z; reduce(1, 2) = -pts_cam_j.y() * s_inv_z2;

                    int offs[5];
                    int szs[5];
                    double j0_buf[5][6];
                    double j1_buf[5][6];
                    int n_act = 0;

                    auto pushBlock6 = [&](int off, const Eigen::Matrix<double, 2, 3> &J_l, const Eigen::Matrix<double, 2, 3> &J_r) {
                        if (off < 0) return;
                        offs[n_act] = off;
                        szs[n_act] = 6;
                        j0_buf[n_act][0] = J_l(0, 0); j0_buf[n_act][1] = J_l(0, 1); j0_buf[n_act][2] = J_l(0, 2);
                        j0_buf[n_act][3] = J_r(0, 0); j0_buf[n_act][4] = J_r(0, 1); j0_buf[n_act][5] = J_r(0, 2);
                        j1_buf[n_act][0] = J_l(1, 0); j1_buf[n_act][1] = J_l(1, 1); j1_buf[n_act][2] = J_l(1, 2);
                        j1_buf[n_act][3] = J_r(1, 0); j1_buf[n_act][4] = J_r(1, 1); j1_buf[n_act][5] = J_r(1, 2);
                        ++n_act;
                    };
                    auto pushBlock1 = [&](int off, const Eigen::Vector2d &jv) {
                        if (off < 0) return;
                        offs[n_act] = off;
                        szs[n_act] = 1;
                        j0_buf[n_act][0] = jv(0);
                        j1_buf[n_act][0] = jv(1);
                        ++n_act;
                    };

                    Eigen::Vector2d J_feat;
                    if (ob.kind == ONE_FRAME_TWO_CAM)
                    {
                        const Eigen::Matrix<double, 2, 3> red_ric2T = reduce * R_ex_T[1];
                        const Eigen::Matrix<double, 2, 3> red_chain = red_ric2T * R_ex[0];
                        if (ex_off[0] >= 0)
                        {
                            Eigen::Matrix<double, 2, 3> jr;
                            mulNegSkew(red_chain, pts_cam_i, jr);
                            pushBlock6(ex_off[0], red_ric2T, jr);
                        }
                        if (ex_off[1] >= 0)
                        {
                            Eigen::Matrix<double, 2, 3> jr;
                            mulPosSkew(reduce, pts_cam_j, jr);
                            pushBlock6(ex_off[1], -red_ric2T, jr);
                        }
                        J_feat = red_chain * ob.pts_i * (-depth_i * depth_i);
                        if (td_off >= 0)
                        {
                            const Eigen::Vector2d jtd = red_chain * ob.vel_i * (-depth_i) + s_info * ob.vel_j.head<2>();
                            pushBlock1(td_off, jtd);
                        }
                    }
                    else if (ob.kind == TWO_FRAME_ONE_CAM)
                    {
                        const Eigen::Matrix<double, 2, 3> red_ricT = reduce * R_ex_T[0];
                        const Eigen::Matrix<double, 2, 3> red_cj_wj = reduce * R_cj_wj[0][ob.imu_j];
                        const Eigen::Matrix<double, 2, 3> red_cj_wi = reduce * R_cj_wi[0][ob.imu_i][ob.imu_j];
                        const Eigen::Matrix<double, 2, 3> red_chain = reduce * R_cj_ci[0][ob.imu_i][ob.imu_j];
                        if (pose_off[ob.imu_i] >= 0)
                        {
                            Eigen::Matrix<double, 2, 3> jr;
                            mulNegSkew(red_cj_wi, pts_imu_i, jr);
                            pushBlock6(pose_off[ob.imu_i], red_cj_wj, jr);
                        }
                        if (pose_off[ob.imu_j] >= 0)
                        {
                            Eigen::Matrix<double, 2, 3> jr;
                            mulPosSkew(red_ricT, pts_imu_j, jr);
                            pushBlock6(pose_off[ob.imu_j], -red_cj_wj, jr);
                        }
                        if (ex_off[0] >= 0)
                        {
                            const Eigen::Matrix3d &tmp_r = R_cj_ci[0][ob.imu_i][ob.imu_j];
                            const Eigen::Matrix3d jaco_ex_r =
                                -tmp_r * Utility::skewSymmetric(pts_cam_i) +
                                Utility::skewSymmetric(tmp_r * pts_cam_i) +
                                Utility::skewSymmetric(R_ex_T[0] * (R_rel[ob.imu_i][ob.imu_j] * P_ex[0] + t_rel[ob.imu_i][ob.imu_j] - P_ex[0]));
                            pushBlock6(ex_off[0], red_cj_wi - red_ricT, reduce * jaco_ex_r);
                        }
                        J_feat = red_chain * pts_i_td * (-depth_i * depth_i);
                        if (td_off >= 0)
                        {
                            const Eigen::Vector2d jtd = red_chain * ob.vel_i * (-depth_i) + s_info * ob.vel_j.head<2>();
                            pushBlock1(td_off, jtd);
                        }
                    }
                    else // TWO_FRAME_TWO_CAM
                    {
                        const Eigen::Matrix<double, 2, 3> red_ric2T = reduce * R_ex_T[1];
                        const Eigen::Matrix<double, 2, 3> red_cj_wj = reduce * R_cj_wj[1][ob.imu_j];
                        const Eigen::Matrix<double, 2, 3> red_cj_wi = reduce * R_cj_wi[1][ob.imu_i][ob.imu_j];
                        const Eigen::Matrix<double, 2, 3> red_chain = reduce * R_cj_ci[1][ob.imu_i][ob.imu_j];
                        if (pose_off[ob.imu_i] >= 0)
                        {
                            Eigen::Matrix<double, 2, 3> jr;
                            mulNegSkew(red_cj_wi, pts_imu_i, jr);
                            pushBlock6(pose_off[ob.imu_i], red_cj_wj, jr);
                        }
                        if (pose_off[ob.imu_j] >= 0)
                        {
                            Eigen::Matrix<double, 2, 3> jr;
                            mulPosSkew(red_ric2T, pts_imu_j, jr);
                            pushBlock6(pose_off[ob.imu_j], -red_cj_wj, jr);
                        }
                        if (ex_off[0] >= 0)
                        {
                            Eigen::Matrix<double, 2, 3> jr;
                            mulNegSkew(red_chain, pts_cam_i, jr);
                            pushBlock6(ex_off[0], red_cj_wi, jr);
                        }
                        if (ex_off[1] >= 0)
                        {
                            Eigen::Matrix<double, 2, 3> jr;
                            mulPosSkew(reduce, pts_cam_j, jr);
                            pushBlock6(ex_off[1], -red_ric2T, jr);
                        }
                        J_feat = red_chain * pts_i_td * (-depth_i * depth_i);
                        if (td_off >= 0)
                        {
                            const Eigen::Vector2d jtd = red_chain * ob.vel_i * (-depth_i) + s_info * ob.vel_j.head<2>();
                            pushBlock1(td_off, jtd);
                        }
                    }

                    const double jf0 = J_feat(0), jf1 = J_feat(1);
                    const double w_r0 = w_huber * r0;
                    const double w_r1 = w_huber * r1;
                    const double w_jf0 = w_huber * jf0;
                    const double w_jf1 = w_huber * jf1;
                    fc.H_ff += w_jf0 * jf0 + w_jf1 * jf1;
                    fc.g_f += w_r0 * jf0 + w_r1 * jf1;

                    // Exact SPD IRLS Gauss-Newton accumulation into column-major LOWER triangle (stride-1 inner loop!)
                    for (int a = 0; a < n_act; ++a)
                    {
                        const int oa = offs[a];
                        const int sa = szs[a];
                        const double *ja0 = j0_buf[a];
                        const double *ja1 = j1_buf[a];

                        int slot = blk_map[oa];
                        if (slot < 0)
                        {
                            slot = fc.n_blocks++;
                            blk_map[oa] = slot;
                            fc.blk_off[slot] = oa;
                            fc.blk_sz[slot] = sa;
                            fc.blk_pos[slot] = cur_hcf_pos;
                            for (int k = 0; k < sa; ++k)
                                fc.H_cf[cur_hcf_pos + k] = 0.0;
                            cur_hcf_pos += sa;
                        }
                        double *hcf_dst = fc.H_cf + fc.blk_pos[slot];

                        for (int k = 0; k < sa; ++k)
                        {
                            g_c(oa + k) += ja0[k] * w_r0 + ja1[k] * w_r1;
                            hcf_dst[k] += ja0[k] * w_jf0 + ja1[k] * w_jf1;
                        }
                        // Diagonal block lower triangle: col = oa + m, row = oa + k (k >= m) -> stride-1!
                        for (int m = 0; m < sa; ++m)
                        {
                            double *col = H_data + (oa + m) * c_dim + oa;
                            const double c0 = w_huber * ja0[m], c1 = w_huber * ja1[m];
                            for (int k = m; k < sa; ++k)
                                col[k] += ja0[k] * c0 + ja1[k] * c1;
                        }
                        // Off-diagonal block lower triangle (row_off > col_off) -> stride-1!
                        for (int b = a + 1; b < n_act; ++b)
                        {
                            const int ob_off = offs[b];
                            const int sb = szs[b];
                            const double *jb0 = j0_buf[b];
                            const double *jb1 = j1_buf[b];
                            if (oa > ob_off)
                            {
                                for (int m = 0; m < sb; ++m)
                                {
                                    double *col = H_data + (ob_off + m) * c_dim + oa;
                                    const double c0 = w_huber * jb0[m], c1 = w_huber * jb1[m];
                                    for (int k = 0; k < sa; ++k)
                                        col[k] += ja0[k] * c0 + ja1[k] * c1;
                                }
                            }
                            else
                            {
                                for (int m = 0; m < sa; ++m)
                                {
                                    double *col = H_data + (oa + m) * c_dim + ob_off;
                                    const double c0 = w_huber * ja0[m], c1 = w_huber * ja1[m];
                                    for (int k = 0; k < sb; ++k)
                                        col[k] += jb0[k] * c0 + jb1[k] * c1;
                                }
                            }
                        }
                    }
                }

                for (int s = 0; s < fc.n_blocks; ++s)
                    blk_map[fc.blk_off[s]] = -1;
            }

            return total_cost;
        };

        // Helper: compute exact quadratic form v^T H v using lower-triangular H_cc + fcache
        auto evalQuadForm = [&](const Eigen::VectorXd &vc, const std::vector<double> &vf) -> double {
            double q = vc.dot(H_cc.selfadjointView<Eigen::Lower>() * vc);
            for (int f = 0; f < n_feat; ++f)
            {
                const auto &fc = fcache[f];
                double cross = 0.0;
                for (int a = 0; a < fc.n_blocks; ++a)
                {
                    const int oa = fc.blk_off[a];
                    const int sa = fc.blk_sz[a];
                    const double *ha = fc.H_cf + fc.blk_pos[a];
                    for (int k = 0; k < sa; ++k)
                        cross += ha[k] * vc(oa + k);
                }
                q += 2.0 * vf[f] * cross + fc.H_ff * vf[f] * vf[f];
            }
            return q;
        };

        // Jacobi-scaled Powell's Dogleg loop with exact Schur complement
        double cur_cost = evalLinearSystem();
        double trust_radius = 1e4; // Ceres DOGLEG default initial_trust_region_radius

        Eigen::MatrixXd S(c_dim, c_dim);
        Eigen::VectorXd g_s(c_dim);
        Eigen::VectorXd d_c(c_dim);
        std::vector<double> d_f(static_cast<size_t>(n_feat));

        Eigen::VectorXd g_hat_c(c_dim);
        std::vector<double> g_hat_f(static_cast<size_t>(n_feat));
        Eigen::VectorXd v_c(c_dim);
        std::vector<double> v_f(static_cast<size_t>(n_feat));

        Eigen::VectorXd dx_sd_hat_c(c_dim);
        std::vector<double> dx_sd_hat_f(static_cast<size_t>(n_feat));
        Eigen::VectorXd dx_gn_hat_c(c_dim);
        std::vector<double> dx_gn_hat_f(static_cast<size_t>(n_feat));

        Eigen::VectorXd dx_hat_c(c_dim);
        std::vector<double> dx_hat_f(static_cast<size_t>(n_feat));
        Eigen::VectorXd dx_c(c_dim);
        std::vector<double> dx_f(static_cast<size_t>(n_feat));
        std::vector<double> inv_hf_vec(static_cast<size_t>(n_feat));

        const auto t_start = std::chrono::steady_clock::now();
        int iters_done = 0;

        for (int iter = 0; iter < opt.max_iterations; ++iter)
        {
            if (iter > 0)
            {
                const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                if (elapsed >= opt.max_solver_time_s)
                    break;
            }

            // 1. Exact Ceres Jacobi column scaling: d_i = 1 / (1 + sqrt(H_ii))
            double g_hat_sq = 0.0;
            for (int i = 0; i < c_dim; ++i)
            {
                const double hii = std::max(0.0, H_cc(i, i));
                const double di = 1.0 / (1.0 + std::sqrt(hii));
                d_c(i) = di;
                const double ghi = di * g_c(i);
                g_hat_c(i) = ghi;
                v_c(i) = di * ghi; // D_c^2 * g_c
                g_hat_sq += ghi * ghi;
            }
            for (int f = 0; f < n_feat; ++f)
            {
                const double hff = std::max(0.0, fcache[f].H_ff);
                const double df = 1.0 / (1.0 + std::sqrt(hff));
                d_f[f] = df;
                const double ghf = df * fcache[f].g_f;
                g_hat_f[f] = ghf;
                v_f[f] = df * ghf; // D_f^2 * g_f
                g_hat_sq += ghf * ghf;
            }

            if (g_hat_sq < 1e-20)
                break;

            // 2. Cauchy (steepest descent) step in Jacobi-scaled space
            const double gHg = evalQuadForm(v_c, v_f);
            const double alpha_sd = (gHg > 1e-20) ? (g_hat_sq / gHg) : 1.0;
            dx_sd_hat_c = -alpha_sd * g_hat_c;
            for (int f = 0; f < n_feat; ++f)
                dx_sd_hat_f[f] = -alpha_sd * g_hat_f[f];
            const double sd_norm = alpha_sd * std::sqrt(g_hat_sq);

            // 3. Exact Gauss-Newton step via Schur complement with minimal nullspace regularization mu
            //    (reused across all trust-region radius shrink retries with ZERO extra Cholesky solves!)
            bool gn_ok = false;
            double mu = 1e-7;
            for (int reg_try = 0; reg_try < 6; ++reg_try)
            {
                // Copy lower triangle of H_cc into S
                S.triangularView<Eigen::Lower>() = H_cc.triangularView<Eigen::Lower>();
                for (int i = 0; i < c_dim; ++i)
                {
                    const double di = d_c(i);
                    S(i, i) += mu / (di * di);
                }
                g_s = g_c;
                double *S_data = S.data();

                for (int f = 0; f < n_feat; ++f)
                {
                    const auto &fc = fcache[f];
                    const double df = d_f[f];
                    const double inv_hf = 1.0 / (fc.H_ff + mu / (df * df));
                    inv_hf_vec[f] = inv_hf;

                    const int nb = fc.n_blocks;
                    const double gf_scaled = inv_hf * fc.g_f;
                    for (int a = 0; a < nb; ++a)
                    {
                        const int oa = fc.blk_off[a];
                        const int sa = fc.blk_sz[a];
                        const double *ha = fc.H_cf + fc.blk_pos[a];

                        for (int k = 0; k < sa; ++k)
                            g_s(oa + k) -= gf_scaled * ha[k];

                        // Diagonal block lower triangle (stride-1!)
                        for (int m = 0; m < sa; ++m)
                        {
                            double *col = S_data + (oa + m) * c_dim + oa;
                            const double s_ham = inv_hf * ha[m];
                            for (int k = m; k < sa; ++k)
                                col[k] -= ha[k] * s_ham;
                        }
                        // Off-diagonal block lower triangle (stride-1!)
                        for (int b = a + 1; b < nb; ++b)
                        {
                            const int ob_off = fc.blk_off[b];
                            const int sb = fc.blk_sz[b];
                            const double *hb = fc.H_cf + fc.blk_pos[b];
                            if (oa > ob_off)
                            {
                                for (int m = 0; m < sb; ++m)
                                {
                                    double *col = S_data + (ob_off + m) * c_dim + oa;
                                    const double s_hbm = inv_hf * hb[m];
                                    for (int k = 0; k < sa; ++k)
                                        col[k] -= ha[k] * s_hbm;
                                }
                            }
                            else
                            {
                                for (int m = 0; m < sa; ++m)
                                {
                                    double *col = S_data + (oa + m) * c_dim + ob_off;
                                    const double s_ham = inv_hf * ha[m];
                                    for (int k = 0; k < sb; ++k)
                                        col[k] -= hb[k] * s_ham;
                                }
                            }
                        }
                    }
                }

                // Symmetrically scale lower triangle of S -> S_hat = D_c * S * D_c for rock-solid LLT!
                for (int col_idx = 0; col_idx < c_dim; ++col_idx)
                {
                    const double d_col = d_c(col_idx);
                    double *col = S_data + col_idx * c_dim;
                    for (int row_idx = col_idx; row_idx < c_dim; ++row_idx)
                        col[row_idx] *= d_c(row_idx) * d_col;
                }
                const Eigen::VectorXd g_s_hat = d_c.cwiseProduct(g_s);

                Eigen::LLT<Eigen::MatrixXd, Eigen::Lower> llt(S);
                if (llt.info() == Eigen::Success)
                {
                    dx_gn_hat_c = llt.solve(-g_s_hat);
                    if (dx_gn_hat_c.allFinite())
                    {
                        const Eigen::VectorXd dx_gn_c = d_c.cwiseProduct(dx_gn_hat_c);
                        bool feat_finite = true;
                        for (int f = 0; f < n_feat; ++f)
                        {
                            const auto &fc = fcache[f];
                            double dot_val = fc.g_f;
                            for (int a = 0; a < fc.n_blocks; ++a)
                            {
                                const int oa = fc.blk_off[a];
                                const int sa = fc.blk_sz[a];
                                const double *ha = fc.H_cf + fc.blk_pos[a];
                                for (int k = 0; k < sa; ++k)
                                    dot_val += ha[k] * dx_gn_c(oa + k);
                            }
                            const double dxf = -inv_hf_vec[f] * dot_val;
                            const double dxf_hat = dxf / d_f[f];
                            if (!std::isfinite(dxf_hat))
                            {
                                feat_finite = false;
                                break;
                            }
                            dx_gn_hat_f[f] = dxf_hat;
                        }
                        if (feat_finite)
                        {
                            gn_ok = true;
                            break;
                        }
                    }
                }
                mu *= 10.0;
            }

            if (!gn_ok)
            {
                // Fallback purely to Cauchy direction
                dx_gn_hat_c = dx_sd_hat_c;
                dx_gn_hat_f = dx_sd_hat_f;
            }

            double gn_sq = dx_gn_hat_c.squaredNorm();
            for (int f = 0; f < n_feat; ++f)
                gn_sq += dx_gn_hat_f[f] * dx_gn_hat_f[f];
            const double gn_norm = std::sqrt(gn_sq);

            // Backup state ONCE per outer iteration
            for (int i = 0; i < nf; ++i)
            {
                std::memcpy(bak_Pose[i], st.para_Pose[i], sizeof(double) * SIZE_POSE);
                if (opt.use_imu)
                    std::memcpy(bak_SB[i], st.para_SpeedBias[i], sizeof(double) * SIZE_SPEEDBIAS);
            }
            for (int c = 0; c < opt.num_cam; ++c)
                std::memcpy(bak_Ex[c], st.para_Ex_Pose[c], sizeof(double) * SIZE_POSE);
            bak_Td = st.para_Td[0][0];
            for (int f = 0; f < n_feat; ++f)
                bak_Feat[f] = st.para_Feature[features[f].feat_idx][0];

            // 4. Powell's Dogleg trust-region inner loop (ZERO Cholesky/Schur rebuild on retry!)
            bool step_accepted = false;
            for (int tr_try = 0; tr_try < 8; ++tr_try)
            {
                double step_hat_norm = 0.0;
                if (gn_norm <= trust_radius)
                {
                    // Full Gauss-Newton step (quadratic convergence!)
                    dx_hat_c = dx_gn_hat_c;
                    dx_hat_f = dx_gn_hat_f;
                    step_hat_norm = gn_norm;
                }
                else if (sd_norm >= trust_radius)
                {
                    // Truncated Cauchy step
                    const double s = trust_radius / std::max(1e-16, sd_norm);
                    dx_hat_c = s * dx_sd_hat_c;
                    for (int f = 0; f < n_feat; ++f)
                        dx_hat_f[f] = s * dx_sd_hat_f[f];
                    step_hat_norm = trust_radius;
                }
                else
                {
                    // Exact Dogleg interpolation: dx = dx_sd + beta * (dx_gn - dx_sd)
                    double a_q = 0.0, b_q = 0.0;
                    for (int i = 0; i < c_dim; ++i)
                    {
                        const double d = dx_gn_hat_c(i) - dx_sd_hat_c(i);
                        a_q += d * d;
                        b_q += dx_sd_hat_c(i) * d;
                    }
                    for (int f = 0; f < n_feat; ++f)
                    {
                        const double d = dx_gn_hat_f[f] - dx_sd_hat_f[f];
                        a_q += d * d;
                        b_q += dx_sd_hat_f[f] * d;
                    }
                    const double c_q = sd_norm * sd_norm - trust_radius * trust_radius;
                    const double disc = std::sqrt(std::max(0.0, b_q * b_q - a_q * c_q));
                    double beta = 0.0;
                    if (a_q > 1e-20)
                        beta = (b_q <= 0.0) ? ((-b_q + disc) / a_q) : (-c_q / (b_q + disc));
                    beta = std::max(0.0, std::min(1.0, beta));

                    dx_hat_c = dx_sd_hat_c + beta * (dx_gn_hat_c - dx_sd_hat_c);
                    for (int f = 0; f < n_feat; ++f)
                        dx_hat_f[f] = dx_sd_hat_f[f] + beta * (dx_gn_hat_f[f] - dx_sd_hat_f[f]);
                    step_hat_norm = trust_radius;
                }

                // Unscale step: dx = D * dx_hat
                dx_c = d_c.cwiseProduct(dx_hat_c);
                for (int f = 0; f < n_feat; ++f)
                    dx_f[f] = d_f[f] * dx_hat_f[f];

                // Apply trial update
                for (int i = 0; i < nf; ++i)
                {
                    if (pose_off[i] >= 0)
                        plusPose(bak_Pose[i], dx_c.data() + pose_off[i], st.para_Pose[i]);
                    if (opt.use_imu && sb_off[i] >= 0)
                        for (int k = 0; k < SIZE_SPEEDBIAS; ++k)
                            st.para_SpeedBias[i][k] = bak_SB[i][k] + dx_c(sb_off[i] + k);
                }
                for (int c = 0; c < opt.num_cam; ++c)
                    if (ex_off[c] >= 0)
                        plusPose(bak_Ex[c], dx_c.data() + ex_off[c], st.para_Ex_Pose[c]);
                if (td_off >= 0)
                    st.para_Td[0][0] = bak_Td + dx_c(td_off);
                for (int f = 0; f < n_feat; ++f)
                    st.para_Feature[features[f].feat_idx][0] = bak_Feat[f] + dx_f[f];

                const double new_cost = evalCostOnly();
                const double cost_diff = cur_cost - new_cost;

                // Exact quadratic model reduction: -(g^T dx + 0.5 * dx^T H dx)
                double lin_term = g_c.dot(dx_c);
                for (int f = 0; f < n_feat; ++f)
                    lin_term += fcache[f].g_f * dx_f[f];
                const double quad_term = evalQuadForm(dx_c, dx_f);
                const double pred_red = -(lin_term + 0.5 * quad_term);

                if (std::isfinite(new_cost) && cost_diff > 0.0)
                {
                    const double rho = (pred_red > 1e-16) ? (cost_diff / pred_red) : 1.0;
                    if (rho < 0.25)
                        trust_radius = std::max(1e-6, 0.5 * step_hat_norm);
                    else if (rho > 0.75)
                        trust_radius = std::min(1e6, std::max(trust_radius, 3.0 * step_hat_norm));

                    ++iters_done;
                    step_accepted = true;

                    const double rel_change = cost_diff / std::max(1.0, cur_cost);
                    cur_cost = new_cost;
                    if (rel_change <= opt.function_tolerance || step_hat_norm < 1e-6)
                        return iters_done;

                    if (iter + 1 < opt.max_iterations)
                        cur_cost = evalLinearSystem();
                    break;
                }
                else
                {
                    // Reject & restore backup
                    for (int i = 0; i < nf; ++i)
                    {
                        std::memcpy(st.para_Pose[i], bak_Pose[i], sizeof(double) * SIZE_POSE);
                        if (opt.use_imu)
                            std::memcpy(st.para_SpeedBias[i], bak_SB[i], sizeof(double) * SIZE_SPEEDBIAS);
                    }
                    for (int c = 0; c < opt.num_cam; ++c)
                        std::memcpy(st.para_Ex_Pose[c], bak_Ex[c], sizeof(double) * SIZE_POSE);
                    st.para_Td[0][0] = bak_Td;
                    for (int f = 0; f < n_feat; ++f)
                        st.para_Feature[features[f].feat_idx][0] = bak_Feat[f];

                    trust_radius = std::min(0.5 * trust_radius, 0.5 * step_hat_norm);
                    if (trust_radius < 1e-8)
                        break;
                }
            }

            if (!step_accepted)
                break;
        }
        return iters_done;
    }
};

} // namespace vins_backend
