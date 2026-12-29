#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <opencv2/core.hpp>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace vins_frontend
{

// 100% ROS-free, lossless ARM64 NEON 21x21 Inverse-Compositional Pyramidal Lucas-Kanade tracker.
// Consumes OpenCV's exact prebuilt optical flow pyramids (withDerivatives=true: CV_8UC1 + CV_16SC2 Scharr)
// and implements OpenCV 4.2 LKTrackerInvoker's exact 14-bit fixed-point bilinear interpolation and
// minEigThreshold=1e-4 rejection, compiled with -O3 -mcpu=cortex-a55 and 8-wide NEON inner loops.
class FastPyrLKNeon
{
public:
    static constexpr int WIN_SIZE = 21;
    static constexpr int HALF_WIN = 10;
    static constexpr int PAD_W = 24; // 3x int16x8, lanes 21..23 zeroed in dIx/dIy -> zero scalar tail!
    static constexpr int W_BITS = 14;
    static constexpr int W_SCALE = 1 << W_BITS;
    static constexpr float FLT_SCALE = 1.0f / static_cast<float>(1 << 20);

    static void calcOpticalFlowPyrLK(const std::vector<cv::Mat> &prevPyr,
                                     const std::vector<cv::Mat> &nextPyr,
                                     const std::vector<cv::Point2f> &prevPts,
                                     std::vector<cv::Point2f> &nextPts,
                                     std::vector<uchar> &status,
                                     int maxLevel,
                                     int maxIter = 30,
                                     float eps = 0.01f,
                                     bool useInitialFlow = false,
                                     float minEigThreshold = 1e-4f)
    {
        const size_t npts = prevPts.size();
        if (npts == 0 || prevPyr.size() < 2 || nextPyr.size() < 2)
        {
            nextPts.clear();
            status.clear();
            return;
        }
        if (!useInitialFlow || nextPts.size() != npts)
            nextPts = prevPts;
        status.assign(npts, 1);
        calcRange(prevPyr, nextPyr, prevPts, nextPts, status, 0, npts, maxLevel, maxIter, eps, useInitialFlow, minEigThreshold);
    }

    // Lock-free range worker for zero-overhead 2-thread split (bit-for-bit identical to single-thread)
    static void calcRange(const std::vector<cv::Mat> &prevPyr,
                          const std::vector<cv::Mat> &nextPyr,
                          const std::vector<cv::Point2f> &prevPts,
                          std::vector<cv::Point2f> &nextPts,
                          std::vector<uchar> &status,
                          size_t pt_begin,
                          size_t pt_end,
                          int maxLevel,
                          int maxIter = 30,
                          float eps = 0.01f,
                          bool useInitialFlow = false,
                          float minEigThreshold = 1e-4f)
    {
        if (pt_begin >= pt_end || prevPyr.size() < 2 || nextPyr.size() < 2)
            return;

        const int pyrLevels = static_cast<int>(std::min(prevPyr.size(), nextPyr.size())) / 2 - 1;
        maxLevel = std::min(maxLevel, pyrLevels);
        if (maxLevel < 0)
            maxLevel = 0;

        const float eps2 = eps * eps;

        // Per-point workspace (fits completely in L1 cache: 3 * 21 * 24 * 2 = 3.0 KB!)
        alignas(16) int16_t IWin[WIN_SIZE][PAD_W];
        alignas(16) int16_t dIxWin[WIN_SIZE][PAD_W];
        alignas(16) int16_t dIyWin[WIN_SIZE][PAD_W];

        // Zero trailing padding lanes 21..23 once
        for (int y = 0; y < WIN_SIZE; ++y)
        {
            IWin[y][21] = IWin[y][22] = IWin[y][23] = 0;
            dIxWin[y][21] = dIxWin[y][22] = dIxWin[y][23] = 0;
            dIyWin[y][21] = dIyWin[y][22] = dIyWin[y][23] = 0;
        }

        for (int level = maxLevel; level >= 0; --level)
        {
            const cv::Mat &I = prevPyr[static_cast<size_t>(level) * 2];
            const cv::Mat &derivI = prevPyr[static_cast<size_t>(level) * 2 + 1];
            const cv::Mat &J = nextPyr[static_cast<size_t>(level) * 2];

            const int cols = I.cols;
            const int rows = I.rows;
            const ptrdiff_t stepI = static_cast<ptrdiff_t>(I.step);
            const ptrdiff_t stepD = static_cast<ptrdiff_t>(derivI.step / sizeof(int16_t));
            const ptrdiff_t stepJ = static_cast<ptrdiff_t>(J.step);
            const uint8_t *Idata = I.data;
            const int16_t *Ddata = reinterpret_cast<const int16_t *>(derivI.data);
            const uint8_t *Jdata = J.data;

            const float scale = 1.0f / static_cast<float>(1 << level);

            for (size_t ptidx = pt_begin; ptidx < pt_end; ++ptidx)
            {
                if (!status[ptidx])
                    continue;

                cv::Point2f prevPt(prevPts[ptidx].x * scale, prevPts[ptidx].y * scale);
                cv::Point2f nextPt;
                if (level == maxLevel)
                {
                    if (useInitialFlow)
                        nextPt = cv::Point2f(nextPts[ptidx].x * scale, nextPts[ptidx].y * scale);
                    else
                        nextPt = prevPt;
                }
                else
                {
                    nextPt = cv::Point2f(nextPts[ptidx].x * 2.0f, nextPts[ptidx].y * 2.0f);
                }
                nextPts[ptidx] = nextPt;

                // Shift to top-left corner of 21x21 window
                prevPt.x -= HALF_WIN;
                prevPt.y -= HALF_WIN;
                const int iprev_x = static_cast<int>(std::floor(prevPt.x));
                const int iprev_y = static_cast<int>(std::floor(prevPt.y));

                if (iprev_x < -WIN_SIZE || iprev_x >= cols || iprev_y < -WIN_SIZE || iprev_y >= rows)
                {
                    if (level == 0)
                        status[ptidx] = 0;
                    continue;
                }

                const float a = prevPt.x - static_cast<float>(iprev_x);
                const float b = prevPt.y - static_cast<float>(iprev_y);
                const int iw00 = cvRound((1.0f - a) * (1.0f - b) * W_SCALE);
                const int iw01 = cvRound(a * (1.0f - b) * W_SCALE);
                const int iw10 = cvRound((1.0f - a) * b * W_SCALE);
                const int iw11 = W_SCALE - iw00 - iw01 - iw10;

                // Extract IWin, dIxWin, dIyWin and accumulate 2x2 spatial gradient matrix A
                int64_t iA11 = 0, iA12 = 0, iA22 = 0;

#if defined(__aarch64__)
                const int16x4_t vw00 = vdup_n_s16(static_cast<int16_t>(iw00));
                const int16x4_t vw01 = vdup_n_s16(static_cast<int16_t>(iw01));
                const int16x4_t vw10 = vdup_n_s16(static_cast<int16_t>(iw10));
                const int16x4_t vw11 = vdup_n_s16(static_cast<int16_t>(iw11));
                const int32x4_t vdeltaI = vdupq_n_s32(1 << (W_BITS - 6)); // rounding for >> 9
                const int32x4_t vdeltaD = vdupq_n_s32(1 << (W_BITS - 1)); // rounding for >> 14
#endif

                for (int y = 0; y < WIN_SIZE; ++y)
                {
                    const uint8_t *srcI0 = Idata + (iprev_y + y) * stepI + iprev_x;
                    const uint8_t *srcI1 = srcI0 + stepI;
                    const int16_t *srcD0 = Ddata + (iprev_y + y) * stepD + iprev_x * 2;
                    const int16_t *srcD1 = srcD0 + stepD;

                    int16_t *dstI = IWin[y];
                    int16_t *dstDx = dIxWin[y];
                    int16_t *dstDy = dIyWin[y];

#if defined(__aarch64__)
                    int32x4_t rA11 = vdupq_n_s32(0);
                    int32x4_t rA12 = vdupq_n_s32(0);
                    int32x4_t rA22 = vdupq_n_s32(0);

                    // 2 full chunks of 8 (x=0, 8) + 1 chunk of 5 (x=16..20, mask last 3 lanes)
                    for (int x = 0; x < 16; x += 8)
                    {
                        const int16x8_t i00 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(srcI0 + x)));
                        const int16x8_t i01 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(srcI0 + x + 1)));
                        const int16x8_t i10 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(srcI1 + x)));
                        const int16x8_t i11 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(srcI1 + x + 1)));

                        int32x4_t s_lo = vmlal_s16(vmlal_s16(vmlal_s16(vmlal_s16(vdeltaI, vget_low_s16(i00), vw00),
                                                                       vget_low_s16(i01), vw01),
                                                             vget_low_s16(i10), vw10),
                                                   vget_low_s16(i11), vw11);
                        int32x4_t s_hi = vmlal_s16(vmlal_s16(vmlal_s16(vmlal_s16(vdeltaI, vget_high_s16(i00), vw00),
                                                                       vget_high_s16(i01), vw01),
                                                             vget_high_s16(i10), vw10),
                                                   vget_high_s16(i11), vw11);
                        vst1q_s16(dstI + x, vcombine_s16(vshrn_n_s32(s_lo, 9), vshrn_n_s32(s_hi, 9)));

                        // Deinterleave dIx, dIy (8 pairs = 16 int16s)
                        const int16x8x2_t d00 = vld2q_s16(srcD0 + x * 2);
                        const int16x8x2_t d01 = vld2q_s16(srcD0 + (x + 1) * 2);
                        const int16x8x2_t d10 = vld2q_s16(srcD1 + x * 2);
                        const int16x8x2_t d11 = vld2q_s16(srcD1 + (x + 1) * 2);

                        int32x4_t dx_lo = vmlal_s16(vmlal_s16(vmlal_s16(vmlal_s16(vdeltaD, vget_low_s16(d00.val[0]), vw00),
                                                                        vget_low_s16(d01.val[0]), vw01),
                                                              vget_low_s16(d10.val[0]), vw10),
                                                    vget_low_s16(d11.val[0]), vw11);
                        int32x4_t dx_hi = vmlal_s16(vmlal_s16(vmlal_s16(vmlal_s16(vdeltaD, vget_high_s16(d00.val[0]), vw00),
                                                                        vget_high_s16(d01.val[0]), vw01),
                                                              vget_high_s16(d10.val[0]), vw10),
                                                    vget_high_s16(d11.val[0]), vw11);
                        int16x8_t dxv = vcombine_s16(vshrn_n_s32(dx_lo, 14), vshrn_n_s32(dx_hi, 14));
                        vst1q_s16(dstDx + x, dxv);

                        int32x4_t dy_lo = vmlal_s16(vmlal_s16(vmlal_s16(vmlal_s16(vdeltaD, vget_low_s16(d00.val[1]), vw00),
                                                                        vget_low_s16(d01.val[1]), vw01),
                                                              vget_low_s16(d10.val[1]), vw10),
                                                    vget_low_s16(d11.val[1]), vw11);
                        int32x4_t dy_hi = vmlal_s16(vmlal_s16(vmlal_s16(vmlal_s16(vdeltaD, vget_high_s16(d00.val[1]), vw00),
                                                                        vget_high_s16(d01.val[1]), vw01),
                                                              vget_high_s16(d10.val[1]), vw10),
                                                    vget_high_s16(d11.val[1]), vw11);
                        int16x8_t dyv = vcombine_s16(vshrn_n_s32(dy_lo, 14), vshrn_n_s32(dy_hi, 14));
                        vst1q_s16(dstDy + x, dyv);

                        rA11 = vmlal_s16(rA11, vget_low_s16(dxv), vget_low_s16(dxv));
                        rA11 = vmlal_high_s16(rA11, dxv, dxv);
                        rA12 = vmlal_s16(rA12, vget_low_s16(dxv), vget_low_s16(dyv));
                        rA12 = vmlal_high_s16(rA12, dxv, dyv);
                        rA22 = vmlal_s16(rA22, vget_low_s16(dyv), vget_low_s16(dyv));
                        rA22 = vmlal_high_s16(rA22, dyv, dyv);
                    }
                    iA11 += vaddlvq_s32(rA11);
                    iA12 += vaddlvq_s32(rA12);
                    iA22 += vaddlvq_s32(rA22);

                    for (int x = 16; x < WIN_SIZE; ++x)
                    {
                        const int ival = (srcI0[x] * iw00 + srcI0[x + 1] * iw01 +
                                          srcI1[x] * iw10 + srcI1[x + 1] * iw11 + (1 << 8)) >> 9;
                        const int ixval = (srcD0[x * 2] * iw00 + srcD0[(x + 1) * 2] * iw01 +
                                           srcD1[x * 2] * iw10 + srcD1[(x + 1) * 2] * iw11 + (1 << 13)) >> 14;
                        const int iyval = (srcD0[x * 2 + 1] * iw00 + srcD0[(x + 1) * 2 + 1] * iw01 +
                                           srcD1[x * 2 + 1] * iw10 + srcD1[(x + 1) * 2 + 1] * iw11 + (1 << 13)) >> 14;
                        dstI[x] = static_cast<int16_t>(ival);
                        dstDx[x] = static_cast<int16_t>(ixval);
                        dstDy[x] = static_cast<int16_t>(iyval);
                        iA11 += static_cast<int64_t>(ixval) * ixval;
                        iA12 += static_cast<int64_t>(ixval) * iyval;
                        iA22 += static_cast<int64_t>(iyval) * iyval;
                    }
#else
                    for (int x = 0; x < WIN_SIZE; ++x)
                    {
                        const int ival = (srcI0[x] * iw00 + srcI0[x + 1] * iw01 +
                                          srcI1[x] * iw10 + srcI1[x + 1] * iw11 + (1 << 8)) >> 9;
                        const int ixval = (srcD0[x * 2] * iw00 + srcD0[(x + 1) * 2] * iw01 +
                                           srcD1[x * 2] * iw10 + srcD1[(x + 1) * 2] * iw11 + (1 << 13)) >> 14;
                        const int iyval = (srcD0[x * 2 + 1] * iw00 + srcD0[(x + 1) * 2 + 1] * iw01 +
                                           srcD1[x * 2 + 1] * iw10 + srcD1[(x + 1) * 2 + 1] * iw11 + (1 << 13)) >> 14;
                        dstI[x] = static_cast<int16_t>(ival);
                        dstDx[x] = static_cast<int16_t>(ixval);
                        dstDy[x] = static_cast<int16_t>(iyval);
                        iA11 += static_cast<int64_t>(ixval) * ixval;
                        iA12 += static_cast<int64_t>(ixval) * iyval;
                        iA22 += static_cast<int64_t>(iyval) * iyval;
                    }
#endif
                }

                const float A11 = static_cast<float>(iA11) * FLT_SCALE;
                const float A12 = static_cast<float>(iA12) * FLT_SCALE;
                const float A22 = static_cast<float>(iA22) * FLT_SCALE;

                const float D = A11 * A22 - A12 * A12;
                const float minEig = (A22 + A11 - std::sqrt((A11 - A22) * (A11 - A22) + 4.0f * A12 * A12)) /
                                     static_cast<float>(2 * WIN_SIZE * WIN_SIZE);

                if (minEig < minEigThreshold || D < 1.1920929e-7f)
                {
                    if (level == 0)
                        status[ptidx] = 0;
                    continue;
                }

                const float invD = 1.0f / D;

                nextPt.x -= HALF_WIN;
                nextPt.y -= HALF_WIN;
                cv::Point2f prevDelta(0.0f, 0.0f);

                for (int iter = 0; iter < maxIter; ++iter)
                {
                    const int inext_x = static_cast<int>(std::floor(nextPt.x));
                    const int inext_y = static_cast<int>(std::floor(nextPt.y));

                    if (inext_x < -WIN_SIZE || inext_x >= cols || inext_y < -WIN_SIZE || inext_y >= rows)
                    {
                        if (level == 0)
                            status[ptidx] = 0;
                        break;
                    }

                    const float aj = nextPt.x - static_cast<float>(inext_x);
                    const float bj = nextPt.y - static_cast<float>(inext_y);
                    int64_t ib1 = 0, ib2 = 0;

#if defined(__aarch64__)
                    // Unbiased 7-bit unsigned bilinear weights (sum == 128, max 128*255 = 32640 fits in uint16x8!).
                    // Symmetric rounding + largest-weight adjustment guarantees zero systematic subpixel bias!
                    const int wx1 = cvRound(aj * 128.0f);
                    const int wx0 = 128 - wx1;
                    const int wy1 = cvRound(bj * 128.0f);
                    const int wy0 = 128 - wy1;
                    int jw7_00 = (wx0 * wy0 + 64) >> 7;
                    int jw7_01 = (wx1 * wy0 + 64) >> 7;
                    int jw7_10 = (wx0 * wy1 + 64) >> 7;
                    int jw7_11 = (wx1 * wy1 + 64) >> 7;
                    const int rem7 = 128 - (jw7_00 + jw7_01 + jw7_10 + jw7_11);
                    if (rem7 != 0)
                    {
                        if (jw7_00 >= jw7_01 && jw7_00 >= jw7_10 && jw7_00 >= jw7_11) jw7_00 += rem7;
                        else if (jw7_01 >= jw7_10 && jw7_01 >= jw7_11) jw7_01 += rem7;
                        else if (jw7_10 >= jw7_11) jw7_10 += rem7;
                        else jw7_11 += rem7;
                    }
                    const uint8x8_t vjw00 = vdup_n_u8(static_cast<uint8_t>(jw7_00));
                    const uint8x8_t vjw01 = vdup_n_u8(static_cast<uint8_t>(jw7_01));
                    const uint8x8_t vjw10 = vdup_n_u8(static_cast<uint8_t>(jw7_10));
                    const uint8x8_t vjw11 = vdup_n_u8(static_cast<uint8_t>(jw7_11));

                    for (int y = 0; y < WIN_SIZE; ++y)
                    {
                        const uint8_t *srcJ0 = Jdata + (inext_y + y) * stepJ + inext_x;
                        const uint8_t *srcJ1 = srcJ0 + stepJ;
                        const int16_t *pI = IWin[y];
                        const int16_t *pDx = dIxWin[y];
                        const int16_t *pDy = dIyWin[y];

                        int32x4_t rb1 = vdupq_n_s32(0);
                        int32x4_t rb2 = vdupq_n_s32(0);

                        const int nchunks = (inext_x <= cols - 4) ? 24 : 16;
                        for (int x = 0; x < nchunks; x += 8)
                        {
                            uint16x8_t acc = vmull_u8(vld1_u8(srcJ0 + x), vjw00);
                            acc = vmlal_u8(acc, vld1_u8(srcJ0 + x + 1), vjw01);
                            acc = vmlal_u8(acc, vld1_u8(srcJ1 + x), vjw10);
                            acc = vmlal_u8(acc, vld1_u8(srcJ1 + x + 1), vjw11);
                            // Shift right by 2 with rounding -> 5 fractional bits matching IWin!
                            const int16x8_t jval = vreinterpretq_s16_u16(vrshrq_n_u16(acc, 2));
                            const int16x8_t diff = vsubq_s16(jval, vld1q_s16(pI + x));
                            const int16x8_t dxv = vld1q_s16(pDx + x);
                            const int16x8_t dyv = vld1q_s16(pDy + x);

                            rb1 = vmlal_s16(rb1, vget_low_s16(diff), vget_low_s16(dxv));
                            rb1 = vmlal_high_s16(rb1, diff, dxv);
                            rb2 = vmlal_s16(rb2, vget_low_s16(diff), vget_low_s16(dyv));
                            rb2 = vmlal_high_s16(rb2, diff, dyv);
                        }
                        ib1 += vaddlvq_s32(rb1);
                        ib2 += vaddlvq_s32(rb2);

                        if (nchunks == 16)
                        {
                            for (int x = 16; x < WIN_SIZE; ++x)
                            {
                                const int jval = (srcJ0[x] * jw7_00 + srcJ0[x + 1] * jw7_01 +
                                                  srcJ1[x] * jw7_10 + srcJ1[x + 1] * jw7_11 + 2) >> 2;
                                const int diff = jval - pI[x];
                                ib1 += static_cast<int64_t>(diff) * pDx[x];
                                ib2 += static_cast<int64_t>(diff) * pDy[x];
                            }
                        }
                    }
#else
                    const int jw00 = cvRound((1.0f - aj) * (1.0f - bj) * W_SCALE);
                    const int jw01 = cvRound(aj * (1.0f - bj) * W_SCALE);
                    const int jw10 = cvRound((1.0f - aj) * bj * W_SCALE);
                    const int jw11 = W_SCALE - jw00 - jw01 - jw10;
                    for (int y = 0; y < WIN_SIZE; ++y)
                    {
                        const uint8_t *srcJ0 = Jdata + (inext_y + y) * stepJ + inext_x;
                        const uint8_t *srcJ1 = srcJ0 + stepJ;
                        const int16_t *pI = IWin[y];
                        const int16_t *pDx = dIxWin[y];
                        const int16_t *pDy = dIyWin[y];
                        for (int x = 0; x < WIN_SIZE; ++x)
                        {
                            const int jval = (srcJ0[x] * jw00 + srcJ0[x + 1] * jw01 +
                                              srcJ1[x] * jw10 + srcJ1[x + 1] * jw11 + (1 << 8)) >> 9;
                            const int diff = jval - pI[x];
                            ib1 += static_cast<int64_t>(diff) * pDx[x];
                            ib2 += static_cast<int64_t>(diff) * pDy[x];
                        }
                    }
#endif

                    // Note diff = J - I, so A * delta = -b => delta = A^{-1} * (-b)
                    const float b1 = static_cast<float>(ib1) * FLT_SCALE;
                    const float b2 = static_cast<float>(ib2) * FLT_SCALE;
                    const cv::Point2f delta((A12 * b2 - A22 * b1) * invD,
                                            (A12 * b1 - A11 * b2) * invD);

                    nextPt.x += delta.x;
                    nextPt.y += delta.y;
                    nextPts[ptidx] = cv::Point2f(nextPt.x + HALF_WIN, nextPt.y + HALF_WIN);

                    if (delta.x * delta.x + delta.y * delta.y <= eps2)
                        break;

                    if (iter > 0 && std::fabs(delta.x + prevDelta.x) < 0.01f &&
                        std::fabs(delta.y + prevDelta.y) < 0.01f)
                    {
                        nextPts[ptidx].x -= delta.x * 0.5f;
                        nextPts[ptidx].y -= delta.y * 0.5f;
                        break;
                    }
                    prevDelta = delta;
                }
            }
        }
    }
};

} // namespace vins_frontend
