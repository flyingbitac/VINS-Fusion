#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace vins_prof
{

inline bool &enabledFlag()
{
    static bool initialized = false;
    static bool enabled = false;
    if (!initialized)
    {
        initialized = true;
        const char *env = std::getenv("VINS_PROFILE");
        if (env && env[0] != '\0' && std::strcmp(env, "0") != 0 &&
            std::strcmp(env, "false") != 0 && std::strcmp(env, "FALSE") != 0)
        {
            enabled = true;
        }
    }
    return enabled;
}

inline bool isEnabled()
{
    return enabledFlag();
}

inline void setEnabled(bool enable)
{
    enabledFlag() = enable;
}

class Timer
{
public:
    Timer() : active_(false) {}

    inline void start(bool enable)
    {
        active_ = enable;
        if (active_)
            t0_ = std::chrono::steady_clock::now();
    }

    inline double elapsedMs() const
    {
        if (!active_)
            return 0.0;
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0_).count();
    }

private:
    bool active_;
    std::chrono::steady_clock::time_point t0_;
};

struct FrontendTimings
{
    double pyr_build = 0.0;
    double lk_fwd = 0.0;
    double lk_rev = 0.0;
    double set_mask = 0.0;
    double gftt = 0.0;
    double stereo_pyr = 0.0;
    double stereo_lk = 0.0;
    double stereo_rev = 0.0;
    double undist = 0.0;
    double track_total = 0.0;

    inline void log() const
    {
        std::fprintf(
            stdout,
            "[VINS_PROF] pyr_build=%.3f lk_fwd=%.3f lk_rev=%.3f set_mask=%.3f "
            "gftt=%.3f stereo_pyr=%.3f stereo_lk=%.3f stereo_rev=%.3f "
            "undist=%.3f track_total=%.3f\n",
            pyr_build, lk_fwd, lk_rev, set_mask,
            gftt, stereo_pyr, stereo_lk, stereo_rev,
            undist, track_total);
    }
};

struct BackendTimings
{
    double opt_prepare = 0.0;
    double ceres_solve = 0.0;
    double marg_pre = 0.0;
    double marg_accum = 0.0;
    double marg_schur = 0.0;
    double marg_decomp = 0.0;
    double marginalize = 0.0;
    double backend_total = 0.0;

    inline void log() const
    {
        std::fprintf(
            stdout,
            "[VINS_PROF] opt_prepare=%.3f ceres_solve=%.3f marg_pre=%.3f "
            "marg_accum=%.3f marg_schur=%.3f marg_decomp=%.3f "
            "marginalize=%.3f backend_total=%.3f\n",
            opt_prepare, ceres_solve, marg_pre,
            marg_accum, marg_schur, marg_decomp,
            marginalize, backend_total);
    }
};

} // namespace vins_prof
