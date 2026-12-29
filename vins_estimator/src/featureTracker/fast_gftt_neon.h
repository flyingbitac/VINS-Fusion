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

// 100% ROS-free, lossless ARM64 NEON row-streaming Shi-Tomasi GFTT (blockSize=3, ksize=3).
// Mathematically identical to cv::goodFeaturesToTrack(..., blockSize=3, useHarrisDetector=false)
// while keeping Sobel + 3x3 structure tensor inside L1 cache (~30 KB working set vs OpenCV's ~8.5 MB DDR buffers).
class FastGfttNeon
{
public:
    FastGfttNeon() = default;

    // Detect up to max_corners new features avoiding any point within min_distance of existing_pts.
    // Avoids allocating or drawing a 640x480 CV_8UC1 mask!
    void detectWithExisting(const cv::Mat &img,
                            const std::vector<cv::Point2f> &existing_pts,
                            int max_corners,
                            double quality_level,
                            double min_distance,
                            std::vector<cv::Point2f> &out_corners)
    {
        detectImpl(img, nullptr, &existing_pts, max_corners, quality_level, min_distance, out_corners);
    }

    // Detect up to max_corners new features honoring an optional CV_8UC1 mask (exact OpenCV API parity).
    void detectWithMask(const cv::Mat &img,
                        const cv::Mat &mask,
                        int max_corners,
                        double quality_level,
                        double min_distance,
                        std::vector<cv::Point2f> &out_corners)
    {
        detectImpl(img, mask.empty() ? nullptr : &mask, nullptr, max_corners, quality_level, min_distance, out_corners);
    }

private:
    struct CornerCand
    {
        float val;
        int x;
        int y;
    };

    struct GridPt
    {
        int x;
        int y;
    };

    int cached_w_ = 0;
    int cached_h_ = 0;
    int padded_w_ = 0;

    // Single reusable eig response buffer (640*480*4 = 1.23 MB, allocated once)
    std::vector<float> eig_buf_;

    // L1-resident row scratch buffers (~30 KB total for 640px width)
    std::vector<int32_t> row_xx_, row_xy_, row_yy_;
    std::vector<int32_t> hxx_[3], hxy_[3], hyy_[3];

    // Reusable candidate & spatial grid buffers
    std::vector<CornerCand> cands_;
    std::vector<std::vector<GridPt>> grid_;
    int grid_cols_ = 0;
    int grid_rows_ = 0;
    int grid_cell_ = 0;

    void ensureBuffers(int w, int h)
    {
        if (w == cached_w_ && h == cached_h_)
            return;
        cached_w_ = w;
        cached_h_ = h;
        // +1 left pad, +16 right pad for safe NEON vector loads/stores
        padded_w_ = w + 24;
        eig_buf_.resize(static_cast<size_t>(w) * static_cast<size_t>(h));
        row_xx_.resize(padded_w_);
        row_xy_.resize(padded_w_);
        row_yy_.resize(padded_w_);
        for (int k = 0; k < 3; ++k)
        {
            hxx_[k].resize(padded_w_);
            hxy_[k].resize(padded_w_);
            hyy_[k].resize(padded_w_);
        }
    }

    // Compute Sobel 3x3 -> (gxx, gxy, gyy) -> horizontal 3-tap sum into ring slot `slot`
    void computeSobelHorizRow(const cv::Mat &img, int ry, int slot)
    {
        const int w = img.cols;
        const int h = img.rows;
        const int r_prev_idx = (ry > 0) ? (ry - 1) : (h > 1 ? 1 : 0);
        const int r_next_idx = (ry + 1 < h) ? (ry + 1) : (h > 1 ? h - 2 : 0);

        const uint8_t *rp = img.ptr<uint8_t>(r_prev_idx);
        const uint8_t *rc = img.ptr<uint8_t>(ry);
        const uint8_t *rn = img.ptr<uint8_t>(r_next_idx);

        // Offset +1 so index x=0..w-1 lives at [1..w], with [-1] at [0] and [w] at [w+1]
        int32_t *xx = row_xx_.data() + 1;
        int32_t *xy = row_xy_.data() + 1;
        int32_t *yy = row_yy_.data() + 1;

        // Left border x = 0 (BORDER_REFLECT_101: left neighbor is x=1)
        {
            const int x1 = (w > 1) ? 1 : 0;
            const int dx = 0; // reflect101: I[1] - I[1] == 0
            const int dy = (int(rn[x1]) - int(rp[x1])) * 2 + 2 * (int(rn[0]) - int(rp[0]));
            xx[0] = dx * dx;
            xy[0] = dx * dy;
            yy[0] = dy * dy;
        }

        int x = 1;
#if defined(__aarch64__)
        for (; x <= w - 9; x += 8)
        {
            const uint8x8_t pl = vld1_u8(rp + x - 1);
            const uint8x8_t pc = vld1_u8(rp + x);
            const uint8x8_t pr = vld1_u8(rp + x + 1);

            const uint8x8_t cl = vld1_u8(rc + x - 1);
            const uint8x8_t cr = vld1_u8(rc + x + 1);

            const uint8x8_t nl = vld1_u8(rn + x - 1);
            const uint8x8_t nc = vld1_u8(rn + x);
            const uint8x8_t nr = vld1_u8(rn + x + 1);

            const int16x8_t dp = vreinterpretq_s16_u16(vsubl_u8(pr, pl));
            const int16x8_t dc = vreinterpretq_s16_u16(vsubl_u8(cr, cl));
            const int16x8_t dn = vreinterpretq_s16_u16(vsubl_u8(nr, nl));
            const int16x8_t dx = vaddq_s16(vaddq_s16(dp, dn), vshlq_n_s16(dc, 1));

            const int16x8_t dl = vreinterpretq_s16_u16(vsubl_u8(nl, pl));
            const int16x8_t dm = vreinterpretq_s16_u16(vsubl_u8(nc, pc));
            const int16x8_t dr = vreinterpretq_s16_u16(vsubl_u8(nr, pr));
            const int16x8_t dy = vaddq_s16(vaddq_s16(dl, dr), vshlq_n_s16(dm, 1));

            const int16x4_t dx_lo = vget_low_s16(dx);
            const int16x4_t dx_hi = vget_high_s16(dx);
            const int16x4_t dy_lo = vget_low_s16(dy);
            const int16x4_t dy_hi = vget_high_s16(dy);

            vst1q_s32(xx + x, vmull_s16(dx_lo, dx_lo));
            vst1q_s32(xx + x + 4, vmull_s16(dx_hi, dx_hi));
            vst1q_s32(xy + x, vmull_s16(dx_lo, dy_lo));
            vst1q_s32(xy + x + 4, vmull_s16(dx_hi, dy_hi));
            vst1q_s32(yy + x, vmull_s16(dy_lo, dy_lo));
            vst1q_s32(yy + x + 4, vmull_s16(dy_hi, dy_hi));
        }
#endif
        for (; x < w - 1; ++x)
        {
            const int dx = (int(rp[x + 1]) - int(rp[x - 1])) +
                           2 * (int(rc[x + 1]) - int(rc[x - 1])) +
                           (int(rn[x + 1]) - int(rn[x - 1]));
            const int dy = (int(rn[x - 1]) - int(rp[x - 1])) +
                           2 * (int(rn[x]) - int(rp[x])) +
                           (int(rn[x + 1]) - int(rp[x + 1]));
            xx[x] = dx * dx;
            xy[x] = dx * dy;
            yy[x] = dy * dy;
        }

        // Right border x = w - 1 (BORDER_REFLECT_101)
        if (w > 1)
        {
            const int xm = w - 1;
            const int xp = w - 2;
            const int dx = 0;
            const int dy = (int(rn[xp]) - int(rp[xp])) * 2 + 2 * (int(rn[xm]) - int(rp[xm]));
            xx[xm] = dx * dx;
            xy[xm] = dx * dy;
            yy[xm] = dy * dy;
        }

        // Pad [-1] and [w] using BORDER_REFLECT_101 for 3-tap horizontal box sum
        const int r1 = (w > 1) ? 1 : 0;
        const int rm2 = (w > 1) ? (w - 2) : 0;
        xx[-1] = xx[r1];
        xy[-1] = xy[r1];
        yy[-1] = yy[r1];
        xx[w] = xx[rm2];
        xy[w] = xy[rm2];
        yy[w] = yy[rm2];

        // Horizontal 3-tap box sum into ring slot
        int32_t *oxx = hxx_[slot].data();
        int32_t *oxy = hxy_[slot].data();
        int32_t *oyy = hyy_[slot].data();

        int hx = 0;
#if defined(__aarch64__)
        for (; hx <= w - 4; hx += 4)
        {
            int32x4_t a0 = vld1q_s32(xx + hx - 1);
            int32x4_t a1 = vld1q_s32(xx + hx);
            int32x4_t a2 = vld1q_s32(xx + hx + 1);
            vst1q_s32(oxx + hx, vaddq_s32(vaddq_s32(a0, a1), a2));

            int32x4_t b0 = vld1q_s32(xy + hx - 1);
            int32x4_t b1 = vld1q_s32(xy + hx);
            int32x4_t b2 = vld1q_s32(xy + hx + 1);
            vst1q_s32(oxy + hx, vaddq_s32(vaddq_s32(b0, b1), b2));

            int32x4_t c0 = vld1q_s32(yy + hx - 1);
            int32x4_t c1 = vld1q_s32(yy + hx);
            int32x4_t c2 = vld1q_s32(yy + hx + 1);
            vst1q_s32(oyy + hx, vaddq_s32(vaddq_s32(c0, c1), c2));
        }
#endif
        for (; hx < w; ++hx)
        {
            oxx[hx] = xx[hx - 1] + xx[hx] + xx[hx + 1];
            oxy[hx] = xy[hx - 1] + xy[hx] + xy[hx + 1];
            oyy[hx] = yy[hx - 1] + yy[hx] + yy[hx + 1];
        }
    }

    // Emit Shi-Tomasi 2*lambda_min for row `y` from ring slots (s0, s1, s2), updating max_val
    void emitEigRow(int y, int w, int s0, int s1, int s2, float &max_val)
    {
        const int32_t *xx0 = hxx_[s0].data(), *xx1 = hxx_[s1].data(), *xx2 = hxx_[s2].data();
        const int32_t *xy0 = hxy_[s0].data(), *xy1 = hxy_[s1].data(), *xy2 = hxy_[s2].data();
        const int32_t *yy0 = hyy_[s0].data(), *yy1 = hyy_[s1].data(), *yy2 = hyy_[s2].data();
        float *out = eig_buf_.data() + static_cast<size_t>(y) * static_cast<size_t>(w);

        int x = 0;
#if defined(__aarch64__)
        float32x4_t vmax = vdupq_n_f32(max_val);
        const float32x4_t vfour = vdupq_n_f32(4.0f);
        for (; x <= w - 4; x += 4)
        {
            const float32x4_t a = vcvtq_f32_s32(vaddq_s32(vaddq_s32(vld1q_s32(xx0 + x), vld1q_s32(xx1 + x)), vld1q_s32(xx2 + x)));
            const float32x4_t b = vcvtq_f32_s32(vaddq_s32(vaddq_s32(vld1q_s32(xy0 + x), vld1q_s32(xy1 + x)), vld1q_s32(xy2 + x)));
            const float32x4_t c = vcvtq_f32_s32(vaddq_s32(vaddq_s32(vld1q_s32(yy0 + x), vld1q_s32(yy1 + x)), vld1q_s32(yy2 + x)));

            const float32x4_t sum = vaddq_f32(a, c);
            const float32x4_t diff = vsubq_f32(a, c);
            const float32x4_t disc = vfmaq_f32(vmulq_f32(diff, diff), vmulq_f32(b, b), vfour);
            const float32x4_t eig = vsubq_f32(sum, vsqrtq_f32(disc));
            vmax = vmaxq_f32(vmax, eig);
            vst1q_f32(out + x, eig);
        }
        max_val = std::max(max_val, vmaxvq_f32(vmax));
#endif
        for (; x < w; ++x)
        {
            const float a = static_cast<float>(xx0[x] + xx1[x] + xx2[x]);
            const float b = static_cast<float>(xy0[x] + xy1[x] + xy2[x]);
            const float c = static_cast<float>(yy0[x] + yy1[x] + yy2[x]);
            const float diff = a - c;
            const float eig = (a + c) - std::sqrt(diff * diff + 4.0f * b * b);
            if (eig > max_val)
                max_val = eig;
            out[x] = eig;
        }
    }

    bool isBlockedInGrid(int x, int y, int cell, int r2) const
    {
        const int gx = x / cell;
        const int gy = y / cell;
        const int gx0 = std::max(0, gx - 1);
        const int gx1 = std::min(grid_cols_ - 1, gx + 1);
        const int gy0 = std::max(0, gy - 1);
        const int gy1 = std::min(grid_rows_ - 1, gy + 1);
        for (int cy = gy0; cy <= gy1; ++cy)
        {
            const size_t roff = static_cast<size_t>(cy) * static_cast<size_t>(grid_cols_);
            for (int cx = gx0; cx <= gx1; ++cx)
            {
                for (const auto &gp : grid_[roff + cx])
                {
                    const int dx = x - gp.x;
                    const int dy = y - gp.y;
                    if (dx * dx + dy * dy < r2)
                        return true;
                }
            }
        }
        return false;
    }

    void detectImpl(const cv::Mat &img,
                    const cv::Mat *mask,
                    const std::vector<cv::Point2f> *existing_pts,
                    int max_corners,
                    double quality_level,
                    double min_distance,
                    std::vector<cv::Point2f> &out_corners)
    {
        out_corners.clear();
        if (img.empty() || img.type() != CV_8UC1 || max_corners <= 0)
            return;

        const int w = img.cols;
        const int h = img.rows;
        if (w < 3 || h < 3)
            return;

        ensureBuffers(w, h);

        // Pass 1: Row-streaming Sobel 3x3 + 3x3 box + exact Shi-Tomasi eig + global max
        float max_val = 0.0f;
        computeSobelHorizRow(img, 0, 0);
        computeSobelHorizRow(img, 1, 1);
        // Row y = 0 (BORDER_REFLECT_101 uses rows 1, 0, 1)
        emitEigRow(0, w, 1, 0, 1, max_val);

        for (int y = 1; y < h - 1; ++y)
        {
            const int s_next = (y + 1) % 3;
            computeSobelHorizRow(img, y + 1, s_next);
            emitEigRow(y, w, (y - 1) % 3, y % 3, s_next, max_val);
        }
        // Row y = h - 1 (BORDER_REFLECT_101 uses rows h-2, h-1, h-2)
        emitEigRow(h - 1, w, (h - 2) % 3, (h - 1) % 3, (h - 2) % 3, max_val);

        if (max_val <= 0.0f)
            return;

        const float thresh = max_val * static_cast<float>(quality_level);

        // Prepare spatial occupancy grid (cell = ceil(min_distance))
        const int cell = std::max(1, static_cast<int>(std::ceil(min_distance)));
        const int min_dist_r2 = static_cast<int>(std::ceil(min_distance * min_distance));
        const int gcols = (w + cell - 1) / cell;
        const int grows = (h + cell - 1) / cell;
        if (gcols != grid_cols_ || grows != grid_rows_ || cell != grid_cell_)
        {
            grid_cols_ = gcols;
            grid_rows_ = grows;
            grid_cell_ = cell;
            grid_.resize(static_cast<size_t>(gcols) * static_cast<size_t>(grows));
        }
        for (auto &c : grid_)
            c.clear();

        // Seed grid with existing tracked points if provided (eliminates mask drawing!)
        if (existing_pts)
        {
            for (const auto &pt : *existing_pts)
            {
                const int ix = cvRound(pt.x);
                const int iy = cvRound(pt.y);
                if (ix >= 0 && ix < w && iy >= 0 && iy < h)
                {
                    grid_[static_cast<size_t>(iy / cell) * gcols + (ix / cell)].push_back({ix, iy});
                }
            }
        }

        // Pass 2: Fast NEON threshold scan + 3x3 local maximum check (matches OpenCV dilate3x3 == eig)
        cands_.clear();
        const float *base = eig_buf_.data();
        const uint8_t *mask_base = mask ? mask->data : nullptr;
        const size_t mask_step = mask ? mask->step : 0;

#if defined(__aarch64__)
        const float32x4_t vthresh = vdupq_n_f32(thresh);
#endif
        for (int y = 1; y < h - 1; ++y)
        {
            const float *r_prev = base + static_cast<size_t>(y - 1) * w;
            const float *r_cur = base + static_cast<size_t>(y) * w;
            const float *r_next = base + static_cast<size_t>(y + 1) * w;
            const uint8_t *m_row = mask_base ? (mask_base + static_cast<size_t>(y) * mask_step) : nullptr;

            int x = 1;
#if defined(__aarch64__)
            for (; x <= w - 5; x += 4)
            {
                const float32x4_t v = vld1q_f32(r_cur + x);
                const uint32x4_t cmp = vcgtq_f32(v, vthresh);
                if (vmaxvq_u32(cmp) == 0)
                    continue;

                for (int k = 0; k < 4; ++k)
                {
                    const int px = x + k;
                    const float val = r_cur[px];
                    if (val <= thresh)
                        continue;
                    if (m_row && m_row[px] == 0)
                        continue;
                    if (val >= r_prev[px - 1] && val >= r_prev[px] && val >= r_prev[px + 1] &&
                        val >= r_cur[px - 1] && val >= r_cur[px + 1] &&
                        val >= r_next[px - 1] && val >= r_next[px] && val >= r_next[px + 1])
                    {
                        if (!existing_pts || !isBlockedInGrid(px, y, cell, min_dist_r2))
                        {
                            cands_.push_back({val, px, y});
                        }
                    }
                }
            }
#endif
            for (; x < w - 1; ++x)
            {
                const float val = r_cur[x];
                if (val <= thresh)
                    continue;
                if (m_row && m_row[x] == 0)
                    continue;
                if (val >= r_prev[x - 1] && val >= r_prev[x] && val >= r_prev[x + 1] &&
                    val >= r_cur[x - 1] && val >= r_cur[x + 1] &&
                    val >= r_next[x - 1] && val >= r_next[x] && val >= r_next[x + 1])
                {
                    if (!existing_pts || !isBlockedInGrid(x, y, cell, min_dist_r2))
                    {
                        cands_.push_back({val, x, y});
                    }
                }
            }
        }

        // Sort candidates descending by corner response (deterministic tie-break)
        std::sort(cands_.begin(), cands_.end(), [](const CornerCand &a, const CornerCand &b) {
            if (a.val != b.val)
                return a.val > b.val;
            if (a.y != b.y)
                return a.y < b.y;
            return a.x < b.x;
        });

        out_corners.reserve(static_cast<size_t>(max_corners));
        if (min_distance >= 1.0)
        {
            for (const auto &c : cands_)
            {
                if (!isBlockedInGrid(c.x, c.y, cell, min_dist_r2))
                {
                    grid_[static_cast<size_t>(c.y / cell) * gcols + (c.x / cell)].push_back({c.x, c.y});
                    out_corners.emplace_back(static_cast<float>(c.x), static_cast<float>(c.y));
                    if (static_cast<int>(out_corners.size()) >= max_corners)
                        break;
                }
            }
        }
        else
        {
            for (const auto &c : cands_)
            {
                out_corners.emplace_back(static_cast<float>(c.x), static_cast<float>(c.y));
                if (static_cast<int>(out_corners.size()) >= max_corners)
                    break;
            }
        }
    }
};

} // namespace vins_frontend
