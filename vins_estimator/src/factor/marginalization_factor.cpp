/*******************************************************
 * Copyright (C) 2019, Aerial Robotics Group, Hong Kong University of Science and Technology
 * 
 * This file is part of VINS.
 * 
 * Licensed under the GNU General Public License v3.0;
 * you may not use this file except in compliance with the License.
 *******************************************************/

#include "marginalization_factor.h"

#include <cmath>
#include <cstring>
#include <numeric>

namespace
{

bool margEnvBoolDefault(const char *name, bool default_val)
{
    const char *v = std::getenv(name);
    if (!v || v[0] == '\0')
        return default_val;
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0)
        return false;
    return true;
}

} // namespace

void ResidualBlockInfo::Evaluate()
{
    // O(1) exact prior Hessian shortcut: MarginalizationFactor has constant J^T J = prior_A
    // and gradient J^T (e0 + J*dx) = prior_b + prior_A * dx. Avoids allocating 25 dense 85x7
    // Jacobian matrices and 325 6x85*85x6 block multiplies during marginalization!
    if (loss_function == nullptr)
    {
        if (const MarginalizationFactor *mf = dynamic_cast<const MarginalizationFactor *>(cost_function))
        {
            const MarginalizationInfo *mi = mf->marginalization_info;
            if (mi && mi->n > 0 && mi->prior_A.rows() == mi->n && mi->prior_b.size() == mi->n)
            {
                const int n = mi->n;
                const int m = mi->m;
                Eigen::VectorXd dx(n);
                const size_t num_keep = mi->keep_block_size.size();
                for (size_t i = 0; i < num_keep; ++i)
                {
                    const int size = mi->keep_block_size[i];
                    const int idx = mi->keep_block_idx[i] - m;
                    const double *px = parameter_blocks[i];
                    const double *px0 = mi->keep_block_data[i];
                    if (size != 7)
                    {
                        dx.segment(idx, size) = Eigen::Map<const Eigen::VectorXd>(px, size) -
                                                Eigen::Map<const Eigen::VectorXd>(px0, size);
                    }
                    else
                    {
                        dx.segment<3>(idx) = Eigen::Map<const Eigen::Vector3d>(px) -
                                             Eigen::Map<const Eigen::Vector3d>(px0);
                        const Eigen::Quaterniond q0(px0[6], px0[3], px0[4], px0[5]);
                        const Eigen::Quaterniond q(px[6], px[3], px[4], px[5]);
                        const Eigen::Quaterniond dq = q0.inverse() * q;
                        const Eigen::Vector3d dq_vec = Utility::positify(dq).vec();
                        dx.segment<3>(idx + 3) = (dq.w() >= 0.0) ? (2.0 * dq_vec) : (-2.0 * dq_vec);
                    }
                }
                is_prior_shortcut = true;
                prior_A_ptr = &mi->prior_A;
                prior_grad = mi->prior_b;
                prior_grad.noalias() += mi->prior_A * dx;
                return;
            }
        }
    }

    residuals.resize(cost_function->num_residuals());

    const std::vector<int> &block_sizes = cost_function->parameter_block_sizes();
    const int num_blocks = static_cast<int>(block_sizes.size());
    raw_jacobians = new double *[num_blocks];
    jacobians.resize(num_blocks);

    for (int i = 0; i < num_blocks; i++)
    {
        jacobians[i].resize(cost_function->num_residuals(), block_sizes[i]);
        raw_jacobians[i] = jacobians[i].data();
    }
    cost_function->Evaluate(parameter_blocks.data(), residuals.data(), raw_jacobians);

    if (loss_function)
    {
        double residual_scaling_, alpha_sq_norm_;
        double sq_norm, rho[3];

        sq_norm = residuals.squaredNorm();
        loss_function->Evaluate(sq_norm, rho);

        double sqrt_rho1_ = std::sqrt(rho[1]);

        if ((sq_norm == 0.0) || (rho[2] <= 0.0))
        {
            residual_scaling_ = sqrt_rho1_;
            alpha_sq_norm_ = 0.0;
        }
        else
        {
            const double D = 1.0 + 2.0 * sq_norm * rho[2] / rho[1];
            const double alpha = 1.0 - std::sqrt(D);
            residual_scaling_ = sqrt_rho1_ / (1.0 - alpha);
            alpha_sq_norm_ = alpha / sq_norm;
        }

        for (int i = 0; i < num_blocks; i++)
        {
            if (alpha_sq_norm_ != 0.0)
            {
                jacobians[i] = sqrt_rho1_ * (jacobians[i] - alpha_sq_norm_ * residuals * (residuals.transpose() * jacobians[i]));
            }
            else
            {
                jacobians[i] *= sqrt_rho1_;
            }
        }

        residuals *= residual_scaling_;
    }
}

MarginalizationInfo::~MarginalizationInfo()
{
    for (auto it = parameter_block_data.begin(); it != parameter_block_data.end(); ++it)
        delete[] it->second;

    for (size_t i = 0; i < factors.size(); i++)
    {
        delete[] factors[i]->raw_jacobians;
        delete factors[i]->cost_function;
        delete factors[i];
    }
}

void MarginalizationInfo::addResidualBlockInfo(ResidualBlockInfo *residual_block_info)
{
    factors.emplace_back(residual_block_info);

    const std::vector<double *> &parameter_blocks = residual_block_info->parameter_blocks;
    const std::vector<int> &parameter_block_sizes = residual_block_info->cost_function->parameter_block_sizes();

    for (size_t i = 0; i < parameter_blocks.size(); i++)
    {
        double *addr = parameter_blocks[i];
        int size = parameter_block_sizes[i];
        parameter_block_size[reinterpret_cast<long>(addr)] = size;
    }

    for (size_t i = 0; i < residual_block_info->drop_set.size(); i++)
    {
        double *addr = parameter_blocks[residual_block_info->drop_set[i]];
        parameter_block_idx[reinterpret_cast<long>(addr)] = 0;
    }
}

void MarginalizationInfo::preMarginalize()
{
    for (auto *it : factors)
    {
        it->Evaluate();

        const std::vector<int> &block_sizes = it->cost_function->parameter_block_sizes();
        for (size_t i = 0; i < block_sizes.size(); i++)
        {
            long addr = reinterpret_cast<long>(it->parameter_blocks[i]);
            int size = block_sizes[i];
            if (parameter_block_data.find(addr) == parameter_block_data.end())
            {
                double *data = new double[size];
                std::memcpy(data, it->parameter_blocks[i], sizeof(double) * static_cast<size_t>(size));
                parameter_block_data[addr] = data;
            }
        }
    }
}

int MarginalizationInfo::localSize(int size) const
{
    return size == 7 ? 6 : size;
}

int MarginalizationInfo::globalSize(int size) const
{
    return size == 6 ? 7 : size;
}

void MarginalizationInfo::marginalize()
{
    const bool prof = vins_prof::isEnabled();
    vins_prof::Timer t_stage;

    // Partition dropped variables into:
    //   [0, m_p): dense pose/speedbias dropped blocks (localSize > 1, typically <= 15)
    //   [m_p, m): scalar dropped blocks (localSize == 1, feature inverse depths -> diagonal D_ff)
    //   [m, m+n): kept blocks
    int pos = 0;
    for (auto &it : parameter_block_idx)
    {
        const int sz = localSize(parameter_block_size[it.first]);
        if (sz > 1)
        {
            it.second = pos;
            pos += sz;
        }
    }
    const int m_p = pos;

    for (auto &it : parameter_block_idx)
    {
        const int sz = localSize(parameter_block_size[it.first]);
        if (sz == 1)
        {
            it.second = pos;
            pos += 1;
        }
    }
    m = pos;
    const int m_f = m - m_p;

    for (const auto &it : parameter_block_size)
    {
        if (parameter_block_idx.find(it.first) == parameter_block_idx.end())
        {
            parameter_block_idx[it.first] = pos;
            pos += localSize(it.second);
        }
    }

    n = pos - m;
    if (m == 0)
    {
        valid = false;
        std::printf("unstable tracking...\n");
        return;
    }

    // Stage 1: Direct zero-allocation Hessian accumulation (eliminates 4x pthread_create/join,
    // 4x dense A/b allocations, 4x unordered_map copies, and thousands of Eigen::MatrixXd copies).
    t_stage.start(prof);
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(pos, pos);
    Eigen::VectorXd b = Eigen::VectorXd::Zero(pos);

    bool ff_is_diagonal = true;
    std::vector<int> blk_idx;
    std::vector<int> blk_sz;
    blk_idx.reserve(64);
    blk_sz.reserve(64);

    for (const auto *it : factors)
    {
        const size_t nb = it->parameter_blocks.size();
        blk_idx.resize(nb);
        blk_sz.resize(nb);
        int f_count_in_factor = 0;
        for (size_t i = 0; i < nb; ++i)
        {
            const long addr = reinterpret_cast<long>(it->parameter_blocks[i]);
            blk_idx[i] = parameter_block_idx[addr];
            blk_sz[i] = localSize(parameter_block_size[addr]);
            if (blk_idx[i] >= m_p && blk_idx[i] < m)
                ++f_count_in_factor;
        }
        if (f_count_in_factor > 1)
            ff_is_diagonal = false;

        if (it->is_prior_shortcut && it->prior_A_ptr)
        {
            // Scatter-add precomputed exact prior_A and prior_grad directly (zero matrix multiplies!)
            const MarginalizationFactor *mf = static_cast<const MarginalizationFactor *>(it->cost_function);
            const MarginalizationInfo *mi = mf->marginalization_info;
            const Eigen::MatrixXd &pA = *it->prior_A_ptr;
            const Eigen::VectorXd &pg = it->prior_grad;
            const int prev_m = mi->m;

            for (size_t i = 0; i < nb; ++i)
            {
                const int idx_i = blk_idx[i];
                const int size_i = blk_sz[i];
                const int src_i = mi->keep_block_idx[i] - prev_m;

                A.block(idx_i, idx_i, size_i, size_i) += pA.block(src_i, src_i, size_i, size_i);
                b.segment(idx_i, size_i) += pg.segment(src_i, size_i);

                for (size_t j = i + 1; j < nb; ++j)
                {
                    const int idx_j = blk_idx[j];
                    const int size_j = blk_sz[j];
                    const int src_j = mi->keep_block_idx[j] - prev_m;

                    if (idx_i < idx_j)
                    {
                        A.block(idx_i, idx_j, size_i, size_j) += pA.block(src_i, src_j, size_i, size_j);
                    }
                    else
                    {
                        A.block(idx_j, idx_i, size_j, size_i) += pA.block(src_j, src_i, size_j, size_i);
                    }
                }
            }
            continue;
        }

        // Fast unrolled specialization for 2-row visual projection factors (99% of factors -> avoids ~4,000 dynamic Eigen GEBP calls)
        if (it->residuals.size() == 2)
        {
            const double r0 = it->residuals(0);
            const double r1 = it->residuals(1);
            for (size_t i = 0; i < nb; ++i)
            {
                const int idx_i = blk_idx[i];
                const int size_i = blk_sz[i];
                const auto &Ji_mat = it->jacobians[i];
                const double *ji0 = Ji_mat.data();
                const double *ji1 = ji0 + Ji_mat.cols();

                for (int a = 0; a < size_i; ++a)
                {
                    const double v0 = ji0[a];
                    const double v1 = ji1[a];
                    b(idx_i + a) += v0 * r0 + v1 * r1;
                    for (int c = a; c < size_i; ++c)
                        A(idx_i + a, idx_i + c) += v0 * ji0[c] + v1 * ji1[c];
                }

                for (size_t j = i + 1; j < nb; ++j)
                {
                    const int idx_j = blk_idx[j];
                    const int size_j = blk_sz[j];
                    const auto &Jj_mat = it->jacobians[j];
                    const double *jj0 = Jj_mat.data();
                    const double *jj1 = jj0 + Jj_mat.cols();

                    if (idx_i < idx_j)
                    {
                        for (int a = 0; a < size_i; ++a)
                        {
                            const double v0 = ji0[a];
                            const double v1 = ji1[a];
                            for (int c = 0; c < size_j; ++c)
                                A(idx_i + a, idx_j + c) += v0 * jj0[c] + v1 * jj1[c];
                        }
                    }
                    else
                    {
                        for (int a = 0; a < size_j; ++a)
                        {
                            const double v0 = jj0[a];
                            const double v1 = jj1[a];
                            for (int c = 0; c < size_i; ++c)
                                A(idx_j + a, idx_i + c) += v0 * ji0[c] + v1 * ji1[c];
                        }
                    }
                }
            }
            continue;
        }

        for (size_t i = 0; i < nb; ++i)
        {
            const int idx_i = blk_idx[i];
            const int size_i = blk_sz[i];
            const auto J_i = it->jacobians[i].leftCols(size_i);

            A.block(idx_i, idx_i, size_i, size_i).noalias() += J_i.transpose() * J_i;
            b.segment(idx_i, size_i).noalias() += J_i.transpose() * it->residuals;

            for (size_t j = i + 1; j < nb; ++j)
            {
                const int idx_j = blk_idx[j];
                const int size_j = blk_sz[j];
                const auto J_j = it->jacobians[j].leftCols(size_j);

                if (idx_i < idx_j)
                {
                    A.block(idx_i, idx_j, size_i, size_j).noalias() += J_i.transpose() * J_j;
                }
                else
                {
                    A.block(idx_j, idx_i, size_j, size_i).noalias() += J_j.transpose() * J_i;
                }
            }
        }
    }

    // Mirror strict upper triangle into lower triangle once so A is exact symmetric
    A.triangularView<Eigen::StrictlyLower>() = A.triangularView<Eigen::StrictlyUpper>().transpose();
    prof_accum_ms = t_stage.elapsedMs();

    // Stage 2: Exact Block-Schur complement A_schur = Arr - Arm * Amm^+ * Amr
    t_stage.start(prof);
    static const bool use_block_schur = margEnvBoolDefault("VINS_MARG_BLOCK_SCHUR", true);

    Eigen::MatrixXd A_schur;
    Eigen::VectorXd b_schur;

    if (use_block_schur && m_f > 0 && ff_is_diagonal)
    {
        // Step 2a: Eliminate purely diagonal feature inverse-depth block D_ff in O(m_f * (m_p + n)^2)
        Eigen::VectorXd d_inv_sqrt(m_f);
        for (int k = 0; k < m_f; ++k)
        {
            const double d = A(m_p + k, m_p + k);
            d_inv_sqrt(k) = (d > eps) ? (1.0 / std::sqrt(d)) : 0.0;
        }

        const Eigen::VectorXd b_f_s = d_inv_sqrt.cwiseProduct(b.segment(m_p, m_f));
        const Eigen::MatrixXd W_r = A.block(m, m_p, n, m_f) * d_inv_sqrt.asDiagonal();

        A_schur = A.block(m, m, n, n);
        A_schur.noalias() -= W_r * W_r.transpose();
        b_schur = b.segment(m, n);
        b_schur.noalias() -= W_r * b_f_s;

        // Step 2b: Eliminate tiny dense pose/speedbias block App_tilde (m_p <= 15)
        if (m_p > 0)
        {
            const Eigen::MatrixXd W_p = A.block(0, m_p, m_p, m_f) * d_inv_sqrt.asDiagonal();

            Eigen::MatrixXd App_tilde = A.block(0, 0, m_p, m_p);
            App_tilde.noalias() -= W_p * W_p.transpose();
            App_tilde = 0.5 * (App_tilde + App_tilde.transpose());

            Eigen::MatrixXd Apr_tilde = A.block(0, m, m_p, n);
            Apr_tilde.noalias() -= W_p * W_r.transpose();

            Eigen::VectorXd bp_tilde = b.segment(0, m_p);
            bp_tilde.noalias() -= W_p * b_f_s;

            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> saes_p(App_tilde);
            const Eigen::VectorXd S_p_inv_sqrt =
                (saes_p.eigenvalues().array() > eps).select(saes_p.eigenvalues().array().inverse().sqrt(), 0.0);

            const Eigen::MatrixXd Q_pT = saes_p.eigenvectors().transpose();
            const Eigen::MatrixXd U_p = S_p_inv_sqrt.asDiagonal() * (Q_pT * Apr_tilde);
            const Eigen::VectorXd v_p = S_p_inv_sqrt.asDiagonal() * (Q_pT * bp_tilde);

            A_schur.noalias() -= U_p.transpose() * U_p;
            b_schur.noalias() -= U_p.transpose() * v_p;
        }
    }
    else
    {
        // General path (also used for MARGIN_SECOND_NEW where m = 6, m_f = 0)
        Eigen::MatrixXd Amm = 0.5 * (A.block(0, 0, m, m) + A.block(0, 0, m, m).transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> saes(Amm);
        const Eigen::VectorXd S_inv_sqrt =
            (saes.eigenvalues().array() > eps).select(saes.eigenvalues().array().inverse().sqrt(), 0.0);

        const Eigen::MatrixXd Q_T = saes.eigenvectors().transpose();
        const Eigen::MatrixXd U = S_inv_sqrt.asDiagonal() * (Q_T * A.block(0, m, m, n));
        const Eigen::VectorXd v = S_inv_sqrt.asDiagonal() * (Q_T * b.segment(0, m));

        A_schur = A.block(m, m, n, n);
        A_schur.noalias() -= U.transpose() * U;
        b_schur = b.segment(m, n);
        b_schur.noalias() -= U.transpose() * v;
    }
    prof_schur_ms = t_stage.elapsedMs();

    // Stage 3: Square-root prior factorization (J^T J = A_schur, J^T e0 = b_schur)
    t_stage.start(prof);
    static const bool use_ldlt = margEnvBoolDefault("VINS_MARG_LDLT", true);

    Eigen::MatrixXd A_sym = 0.5 * (A_schur + A_schur.transpose());
    prior_A = A_sym;
    prior_b = b_schur;
    bool ldlt_ok = false;

    if (use_ldlt && n > 0)
    {
        Eigen::LDLT<Eigen::MatrixXd> ldlt(A_sym);
        if (ldlt.info() == Eigen::Success)
        {
            const Eigen::VectorXd &D = ldlt.vectorD();
            const double d_max = D.maxCoeff();
            const double d_min = D.minCoeff();
            if (d_min > -1e-4 * std::max(1.0, d_max))
            {
                // Eigen LDLT satisfies: P * A_sym * P^T = L * D * L^T
                // => A_sym = (D^{1/2} * L^T * P)^T * (D^{1/2} * L^T * P)
                // => J = D^{1/2} * U * P, and L * (D^{1/2} * e0) = P * b_schur
                Eigen::VectorXd y = ldlt.transpositionsP() * b_schur;
                ldlt.matrixL().solveInPlace(y);

                Eigen::MatrixXd J_perm = Eigen::MatrixXd::Zero(n, n);
                linearized_residuals.resize(n);

                const Eigen::MatrixXd U_mat = ldlt.matrixU();
                for (int i = 0; i < n; ++i)
                {
                    if (D(i) > eps)
                    {
                        const double s = std::sqrt(D(i));
                        J_perm.row(i).tail(n - i) = s * U_mat.row(i).tail(n - i);
                        linearized_residuals(i) = y(i) / s;
                    }
                    else
                    {
                        linearized_residuals(i) = 0.0;
                    }
                }
                linearized_jacobians = J_perm * ldlt.transpositionsP().transpose();
                ldlt_ok = true;
            }
        }
    }

    if (!ldlt_ok)
    {
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> saes2(A_sym);
        Eigen::VectorXd S = (saes2.eigenvalues().array() > eps).select(saes2.eigenvalues().array(), 0.0);
        Eigen::VectorXd S_inv = (saes2.eigenvalues().array() > eps).select(saes2.eigenvalues().array().inverse(), 0.0);

        Eigen::VectorXd S_sqrt = S.cwiseSqrt();
        Eigen::VectorXd S_inv_sqrt = S_inv.cwiseSqrt();

        linearized_jacobians = S_sqrt.asDiagonal() * saes2.eigenvectors().transpose();
        linearized_residuals = S_inv_sqrt.asDiagonal() * (saes2.eigenvectors().transpose() * b_schur);
    }
    prof_decomp_ms = t_stage.elapsedMs();
}

std::vector<double *> MarginalizationInfo::getParameterBlocks(std::unordered_map<long, double *> &addr_shift)
{
    std::vector<double *> keep_block_addr;
    keep_block_size.clear();
    keep_block_idx.clear();
    keep_block_data.clear();

    for (const auto &it : parameter_block_idx)
    {
        if (it.second >= m)
        {
            keep_block_size.push_back(parameter_block_size[it.first]);
            keep_block_idx.push_back(parameter_block_idx[it.first]);
            keep_block_data.push_back(parameter_block_data[it.first]);
            keep_block_addr.push_back(addr_shift[it.first]);
        }
    }
    sum_block_size = std::accumulate(std::begin(keep_block_size), std::end(keep_block_size), 0);

    return keep_block_addr;
}

MarginalizationFactor::MarginalizationFactor(MarginalizationInfo* _marginalization_info)
    : marginalization_info(_marginalization_info)
{
    for (auto it : marginalization_info->keep_block_size)
    {
        mutable_parameter_block_sizes()->push_back(it);
    }
    set_num_residuals(marginalization_info->n);
}

bool MarginalizationFactor::Evaluate(double const *const *parameters, double *residuals, double **jacobians) const
{
    const int n = marginalization_info->n;
    const int m = marginalization_info->m;
    const auto &keep_sizes = marginalization_info->keep_block_size;
    const auto &keep_idxs = marginalization_info->keep_block_idx;
    const auto &keep_datas = marginalization_info->keep_block_data;

    Eigen::VectorXd dx(n);
    const size_t num_keep = keep_sizes.size();
    for (size_t i = 0; i < num_keep; i++)
    {
        const int size = keep_sizes[i];
        const int idx = keep_idxs[i] - m;
        const double *px = parameters[i];
        const double *px0 = keep_datas[i];
        if (size != 7)
        {
            dx.segment(idx, size) = Eigen::Map<const Eigen::VectorXd>(px, size) -
                                    Eigen::Map<const Eigen::VectorXd>(px0, size);
        }
        else
        {
            dx.segment<3>(idx) = Eigen::Map<const Eigen::Vector3d>(px) -
                                 Eigen::Map<const Eigen::Vector3d>(px0);
            const Eigen::Quaterniond q0(px0[6], px0[3], px0[4], px0[5]);
            const Eigen::Quaterniond q(px[6], px[3], px[4], px[5]);
            const Eigen::Quaterniond dq = q0.inverse() * q;
            const Eigen::Vector3d dq_vec = Utility::positify(dq).vec();
            if (dq.w() >= 0.0)
                dx.segment<3>(idx + 3) = 2.0 * dq_vec;
            else
                dx.segment<3>(idx + 3) = -2.0 * dq_vec;
        }
    }

    Eigen::Map<Eigen::VectorXd> res(residuals, n);
    res = marginalization_info->linearized_residuals;
    res.noalias() += marginalization_info->linearized_jacobians * dx;

    if (jacobians)
    {
        for (size_t i = 0; i < num_keep; i++)
        {
            if (jacobians[i])
            {
                const int size = keep_sizes[i];
                const int local_size = marginalization_info->localSize(size);
                const int idx = keep_idxs[i] - m;
                Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> jacobian(jacobians[i], n, size);
                jacobian.leftCols(local_size) = marginalization_info->linearized_jacobians.middleCols(idx, local_size);
                if (size > local_size)
                    jacobian.rightCols(size - local_size).setZero();
            }
        }
    }
    return true;
}
