#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

#include <eigen3/Eigen/Dense>

// Standalone mathematical parity verification for L1 marginalization & factor optimizations
static bool testBlockSchurAndLDLT()
{
    std::mt19937 rng(42);
    std::normal_distribution<double> nd(0.0, 1.0);
    const double eps = 1e-8;

    // Simulate realistic VINS MARGIN_OLD Hessian:
    // m_p = 15 (Pose0=6 + SpeedBias0=9), m_f = 60 (feature inverse depths), n = 85 (kept states)
    // Include 4-DOF unobservable VIO nullspace in kept states!
    const int m_p = 15;
    const int m_f = 60;
    const int m = m_p + m_f;
    const int n = 85;
    const int pos = m + n;

    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(pos, pos);
    Eigen::VectorXd b = Eigen::VectorXd::Zero(pos);

    // 1. Add prior + IMU factors on (p, r) with a 4-DOF nullspace on kept states
    const int n_obs_rows = 120;
    Eigen::MatrixXd J_pr = Eigen::MatrixXd::Zero(n_obs_rows, pos);
    for (int r = 0; r < n_obs_rows; ++r)
    {
        for (int c = 0; c < m_p; ++c)
            J_pr(r, c) = nd(rng);
        for (int c = 0; c < n - 4; ++c) // last 4 kept DOFs are in nullspace
            J_pr(r, m + c) = nd(rng);
    }
    Eigen::VectorXd res_pr(n_obs_rows);
    for (int r = 0; r < n_obs_rows; ++r)
        res_pr(r) = nd(rng);

    A.noalias() += J_pr.transpose() * J_pr;
    b.noalias() += J_pr.transpose() * res_pr;

    // 2. Add visual projection factors coupling p, one feature k in [m_p, m), and kept poses r (excluding nullspace)
    for (int k = 0; k < m_f; ++k)
    {
        const int obs = 4 + (k % 5);
        for (int o = 0; o < obs; ++o)
        {
            Eigen::Matrix<double, 2, Eigen::Dynamic> Jf = Eigen::Matrix<double, 2, Eigen::Dynamic>::Zero(2, pos);
            for (int r = 0; r < 2; ++r)
            {
                for (int c = 0; c < 6; ++c)
                    Jf(r, c) = nd(rng) * 10.0;
                Jf(r, m_p + k) = (k == 59 ? 0.0 : nd(rng) * 20.0); // feature 59 has zero info (edge case!)
                const int pose_off = (o * 6) % (n - 10);
                for (int c = 0; c < 6; ++c)
                    Jf(r, m + pose_off + c) = nd(rng) * 10.0;
            }
            Eigen::Vector2d rf(nd(rng), nd(rng));
            A.noalias() += Jf.transpose() * Jf;
            b.noalias() += Jf.transpose() * rf;
        }
    }

    // Reference: original VINS-Fusion SelfAdjointEigenSolver(Amm) + Arm * Amm_inv * Amr
    Eigen::MatrixXd Amm = 0.5 * (A.block(0, 0, m, m) + A.block(0, 0, m, m).transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> saes(Amm);
    Eigen::MatrixXd Amm_inv =
        saes.eigenvectors() *
        Eigen::VectorXd((saes.eigenvalues().array() > eps).select(saes.eigenvalues().array().inverse(), 0.0)).asDiagonal() *
        saes.eigenvectors().transpose();

    Eigen::MatrixXd A_ref = A.block(m, m, n, n) - A.block(m, 0, n, m) * Amm_inv * A.block(0, m, m, n);
    Eigen::VectorXd b_ref = b.segment(m, n) - A.block(m, 0, n, m) * Amm_inv * b.segment(0, m);

    // L1 Block-Schur elimination
    Eigen::VectorXd d_inv_sqrt(m_f);
    for (int k = 0; k < m_f; ++k)
    {
        const double d = A(m_p + k, m_p + k);
        d_inv_sqrt(k) = (d > eps) ? (1.0 / std::sqrt(d)) : 0.0;
    }
    const Eigen::VectorXd b_f_s = d_inv_sqrt.cwiseProduct(b.segment(m_p, m_f));
    const Eigen::MatrixXd W_r = A.block(m, m_p, n, m_f) * d_inv_sqrt.asDiagonal();
    const Eigen::MatrixXd W_p = A.block(0, m_p, m_p, m_f) * d_inv_sqrt.asDiagonal();

    Eigen::MatrixXd A_opt = A.block(m, m, n, n);
    A_opt.noalias() -= W_r * W_r.transpose();
    Eigen::VectorXd b_opt = b.segment(m, n);
    b_opt.noalias() -= W_r * b_f_s;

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

    A_opt.noalias() -= U_p.transpose() * U_p;
    b_opt.noalias() -= U_p.transpose() * v_p;

    const double err_A = (A_opt - A_ref).cwiseAbs().maxCoeff();
    const double rel_A = (A_opt - A_ref).norm() / std::max(1.0, A_ref.norm());
    const double err_b = (b_opt - b_ref).cwiseAbs().maxCoeff();
    const double rel_b = (b_opt - b_ref).norm() / std::max(1.0, b_ref.norm());

    std::printf("[Block-Schur] max_abs_A=%.3e rel_A=%.3e max_abs_b=%.3e rel_b=%.3e\n",
                err_A, rel_A, err_b, rel_b);

    // L1 Pivoted LDLT square-root factorization on rank-deficient A_sym (4-DOF nullspace)
    Eigen::MatrixXd A_sym = 0.5 * (A_opt + A_opt.transpose());
    Eigen::LDLT<Eigen::MatrixXd> ldlt(A_sym);
    const Eigen::VectorXd &D = ldlt.vectorD();

    Eigen::VectorXd y = ldlt.transpositionsP() * b_opt;
    ldlt.matrixL().solveInPlace(y);

    Eigen::MatrixXd J_perm = Eigen::MatrixXd::Zero(n, n);
    Eigen::VectorXd e0 = Eigen::VectorXd::Zero(n);
    const Eigen::MatrixXd U_mat = ldlt.matrixU();
    for (int i = 0; i < n; ++i)
    {
        if (D(i) > eps)
        {
            const double s = std::sqrt(D(i));
            J_perm.row(i).tail(n - i) = s * U_mat.row(i).tail(n - i);
            e0(i) = y(i) / s;
        }
    }
    Eigen::MatrixXd J = J_perm * ldlt.transpositionsP().transpose();

    const double ldlt_A_rel = (J.transpose() * J - A_sym).norm() / std::max(1.0, A_sym.norm());
    const double ldlt_b_rel = (J.transpose() * e0 - b_opt).norm() / std::max(1.0, b_opt.norm());
    const double ldlt_A_max = (J.transpose() * J - A_sym).cwiseAbs().maxCoeff();
    const double ldlt_b_max = (J.transpose() * e0 - b_opt).cwiseAbs().maxCoeff();

    std::printf("[Pivoted-LDLT] max_abs_JTJ=%.3e rel_JTJ=%.3e max_abs_JTe=%.3e rel_JTe=%.3e (min_D=%.3e)\n",
                ldlt_A_max, ldlt_A_rel, ldlt_b_max, ldlt_b_rel, D.minCoeff());

    return (rel_A < 1e-10) && (rel_b < 1e-10) && (ldlt_A_rel < 1e-10) && (ldlt_b_rel < 1e-10);
}

int main()
{
    bool ok = testBlockSchurAndLDLT();
    std::printf("L1_MATH_TEST: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
