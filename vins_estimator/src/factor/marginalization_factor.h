/*******************************************************
 * Copyright (C) 2019, Aerial Robotics Group, Hong Kong University of Science and Technology
 * 
 * This file is part of VINS.
 * 
 * Licensed under the GNU General Public License v3.0;
 * you may not use this file except in compliance with the License.
 *******************************************************/

#pragma once

#include <cstdlib>
#include <unordered_map>
#include <vector>

#include <ceres/ceres.h>
#include <eigen3/Eigen/Dense>

#include "../utility/utility.h"
#include "../utility/tic_toc.h"
#include "../utility/vins_profiler.h"

const int NUM_THREADS = 4;

struct ResidualBlockInfo
{
    ResidualBlockInfo(ceres::CostFunction *_cost_function, ceres::LossFunction *_loss_function, std::vector<double *> _parameter_blocks, std::vector<int> _drop_set)
        : cost_function(_cost_function), loss_function(_loss_function), parameter_blocks(_parameter_blocks), drop_set(_drop_set) {}

    void Evaluate();

    ceres::CostFunction *cost_function;
    ceres::LossFunction *loss_function;
    std::vector<double *> parameter_blocks;
    std::vector<int> drop_set;

    double **raw_jacobians = nullptr;
    std::vector<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> jacobians;
    Eigen::VectorXd residuals;

    // Fast O(1) constant-Hessian shortcut for MarginalizationFactor prior blocks
    bool is_prior_shortcut = false;
    const Eigen::MatrixXd *prior_A_ptr = nullptr;
    Eigen::VectorXd prior_grad;

    int localSize(int size) const
    {
        return size == 7 ? 6 : size;
    }
};

class MarginalizationInfo
{
  public:
    MarginalizationInfo() { valid = true; }
    ~MarginalizationInfo();
    int localSize(int size) const;
    int globalSize(int size) const;
    void addResidualBlockInfo(ResidualBlockInfo *residual_block_info);
    void preMarginalize();
    void marginalize();
    std::vector<double *> getParameterBlocks(std::unordered_map<long, double *> &addr_shift);

    std::vector<ResidualBlockInfo *> factors;
    int m = 0, n = 0;
    std::unordered_map<long, int> parameter_block_size; // global size
    int sum_block_size = 0;
    std::unordered_map<long, int> parameter_block_idx; // local size
    std::unordered_map<long, double *> parameter_block_data;

    std::vector<int> keep_block_size; // global size
    std::vector<int> keep_block_idx;  // local size
    std::vector<double *> keep_block_data;

    Eigen::MatrixXd linearized_jacobians;
    Eigen::VectorXd linearized_residuals;
    Eigen::MatrixXd prior_A; // exact n x n Hessian A_sym (= J^T J) for O(1) prior reuse
    Eigen::VectorXd prior_b; // exact n-vector gradient b_schur (= J^T e0)
    const double eps = 1e-8;
    bool valid = true;

    // Optional sub-stage profiling timings (populated only when vins_prof::isEnabled())
    double prof_accum_ms = 0.0;
    double prof_schur_ms = 0.0;
    double prof_decomp_ms = 0.0;
};

class MarginalizationFactor : public ceres::CostFunction
{
  public:
    MarginalizationFactor(MarginalizationInfo* _marginalization_info);
    virtual bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const;

    MarginalizationInfo* marginalization_info;
};
