#include "rkgpu_gftt.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

#ifdef VINS_HAS_RKGPU
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#endif

namespace
{
#ifdef VINS_HAS_RKGPU
using Clock = std::chrono::steady_clock;

double elapsedMs(const Clock::time_point &a, const Clock::time_point &b)
{
    return std::chrono::duration<double, std::milli>(b - a).count();
}

struct GpuCandidate
{
    uint32_t xy;
    float val;
};

struct GpuCandHeader
{
    uint32_t count;
    uint32_t max_bits;
};

constexpr uint32_t kMaxGpuCandidates = 65536u;
constexpr uint32_t kFastMapCandidates = 8192u;
#endif
} // namespace

class RkGpuGftt::Impl
{
public:
#ifdef VINS_HAS_RKGPU
    ~Impl() { shutdown(); }

    void shutdown()
    {
        bool context_current = false;
        if (display_ != EGL_NO_DISPLAY && context_ != EGL_NO_CONTEXT)
        {
            context_current = eglGetCurrentContext() == context_ ||
                              eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE, context_);
        }
        if (context_current)
        {
            if (input_buffer_ != 0)
            {
                const GLuint bufs[] = {input_buffer_, cand_buffer_};
                glDeleteBuffers(2, bufs);
            }
            if (fused_program_ != 0)
                glDeleteProgram(fused_program_);
            eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        }
        if (display_ != EGL_NO_DISPLAY && context_ != EGL_NO_CONTEXT)
            eglDestroyContext(display_, context_);
        if (display_ != EGL_NO_DISPLAY)
            eglTerminate(display_);
        eglReleaseThread();

        display_ = EGL_NO_DISPLAY;
        context_ = EGL_NO_CONTEXT;
        fused_program_ = 0;
        input_buffer_ = 0;
        cand_buffer_ = 0;
        loc_w_ = loc_h_ = loc_quality_ = loc_max_cands_ = -1;
        width_ = height_ = pixels_ = 0;
        initialized_ = false;
        async_pending_ = false;
        renderer_.clear();
        packed_staging_.clear();
        host_cands_.clear();
        grid_heads_.clear();
        grid_pts_.clear();
        grid_next_.clear();
    }

    bool submitAsync(const cv::Mat &image,
                     double quality_level,
                     std::string &error)
    {
        try
        {
            if (image.empty() || image.type() != CV_8UC1 || !image.isContinuous())
                throw std::runtime_error("RK GPU GFTT requires a non-empty continuous CV_8UC1 image");
            if (!std::isfinite(quality_level) || quality_level <= 0.0 || quality_level > 1.0)
                throw std::runtime_error("invalid GFTT quality_level");
            if (image.total() > static_cast<size_t>(std::numeric_limits<int>::max()))
                throw std::runtime_error("RK GPU GFTT image is too large");

            ensureInitialized();
            ensureBuffers(image.cols, image.rows);

            const Clock::time_point t0 = Clock::now();
            uploadAndDispatch(image, quality_level, /*blocking_finish=*/false);
            async_upload_ms_ = elapsedMs(t0, Clock::now());
            async_pending_ = true;
            return true;
        }
        catch (const std::exception &ex)
        {
            async_pending_ = false;
            error = ex.what();
            return false;
        }
    }

    bool finishAsync(const std::vector<cv::Point2f> *existing_pts,
                     const cv::Mat &mask,
                     int max_corners,
                     double quality_level,
                     double min_distance,
                     std::vector<cv::Point2f> &points,
                     RkGpuGfttTiming &timing,
                     std::string &error)
    {
        try
        {
            if (!async_pending_)
                throw std::runtime_error("finishAsync called without pending submitAsync");
            async_pending_ = false;
            if (!mask.empty() && (mask.type() != CV_8UC1 || mask.cols != width_ || mask.rows != height_))
                throw std::runtime_error("RK GPU GFTT mask must be empty or CV_8UC1 with image size");
            if (max_corners <= 0 || !std::isfinite(quality_level) ||
                quality_level <= 0.0 || quality_level > 1.0 ||
                !std::isfinite(min_distance) || min_distance < 0.0 ||
                min_distance > static_cast<double>(std::numeric_limits<int>::max()))
                throw std::runtime_error("invalid GFTT parameters");

            const Clock::time_point t_wait0 = Clock::now();
            uint32_t total_cands = 0;
            float max_val = 0.0f;
            readbackCandidates(total_cands, max_val);
            const Clock::time_point t_rb = Clock::now();

            selectPoints(existing_pts, mask, max_val, max_corners, quality_level, min_distance, points);
            const Clock::time_point t_end = Clock::now();

            timing.upload_ms = async_upload_ms_;
            timing.dispatch_ms = 0.0;
            timing.readback_ms = elapsedMs(t_wait0, t_rb);
            timing.response_ms = async_upload_ms_ + timing.readback_ms;
            timing.selection_ms = elapsedMs(t_rb, t_end);
            timing.total_ms = timing.response_ms + timing.selection_ms;
            timing.gpu_candidates = static_cast<int>(total_cands);
            return true;
        }
        catch (const std::exception &ex)
        {
            async_pending_ = false;
            error = ex.what();
            return false;
        }
    }

    void discardAsync()
    {
        async_pending_ = false;
    }

    bool run(const cv::Mat &image,
             const std::vector<cv::Point2f> *existing_pts,
             const cv::Mat &mask,
             int max_corners,
             double quality_level,
             double min_distance,
             std::vector<cv::Point2f> &points,
             RkGpuGfttTiming &timing,
             std::string &error)
    {
        try
        {
            if (image.empty() || image.type() != CV_8UC1 || !image.isContinuous())
                throw std::runtime_error("RK GPU GFTT requires a non-empty continuous CV_8UC1 image");
            if (!mask.empty() && (mask.type() != CV_8UC1 || mask.size() != image.size()))
                throw std::runtime_error("RK GPU GFTT mask must be empty or CV_8UC1 with image size");
            if (max_corners <= 0 || !std::isfinite(quality_level) ||
                quality_level <= 0.0 || quality_level > 1.0 ||
                !std::isfinite(min_distance) || min_distance < 0.0 ||
                min_distance > static_cast<double>(std::numeric_limits<int>::max()))
                throw std::runtime_error("invalid GFTT parameters");
            if (image.total() > static_cast<size_t>(std::numeric_limits<int>::max()))
                throw std::runtime_error("RK GPU GFTT image is too large");

            ensureInitialized();
            ensureBuffers(image.cols, image.rows);
            async_pending_ = false;

            const Clock::time_point t0 = Clock::now();
            Clock::time_point t_upload;
            uploadAndDispatch(image, quality_level, /*blocking_finish=*/true, &t_upload);
            const Clock::time_point t_dispatch = Clock::now();

            uint32_t total_cands = 0;
            float max_val = 0.0f;
            readbackCandidates(total_cands, max_val);
            const Clock::time_point t_readback = Clock::now();

            selectPoints(existing_pts, mask, max_val, max_corners, quality_level, min_distance, points);
            const Clock::time_point t_end = Clock::now();

            timing.upload_ms = elapsedMs(t0, t_upload);
            timing.dispatch_ms = elapsedMs(t_upload, t_dispatch);
            timing.readback_ms = elapsedMs(t_dispatch, t_readback);
            timing.response_ms = elapsedMs(t0, t_readback);
            timing.selection_ms = elapsedMs(t_readback, t_end);
            timing.total_ms = elapsedMs(t0, t_end);
            timing.gpu_candidates = static_cast<int>(total_cands);
            return true;
        }
        catch (const std::exception &ex)
        {
            error = ex.what();
            return false;
        }
    }

    std::string renderer() const { return renderer_; }

private:
    void uploadAndDispatch(const cv::Mat &image,
                           double quality_level,
                           bool blocking_finish,
                           Clock::time_point *upload_done = nullptr)
    {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, input_buffer_);
        if ((pixels_ & 3) == 0)
        {
            glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0,
                            static_cast<GLsizeiptr>(pixels_), image.data);
        }
        else
        {
            const size_t padded = static_cast<size_t>((pixels_ + 3) & ~3);
            packed_staging_.resize(padded, 0);
            std::memcpy(packed_staging_.data(), image.data, static_cast<size_t>(pixels_));
            glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0,
                            static_cast<GLsizeiptr>(padded), packed_staging_.data());
        }

        const GpuCandHeader zero_hdr{0u, 0u};
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, cand_buffer_);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GpuCandHeader), &zero_hdr);

        if (upload_done)
            *upload_done = Clock::now();

        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, input_buffer_);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, cand_buffer_);
        glUseProgram(fused_program_);
        glUniform1i(loc_w_, width_);
        glUniform1i(loc_h_, height_);
        glUniform1f(loc_quality_, static_cast<float>(quality_level));
        glUniform1ui(loc_max_cands_, kMaxGpuCandidates);
        glDispatchCompute(static_cast<GLuint>((width_ + 15) / 16),
                          static_cast<GLuint>((height_ + 15) / 16), 1u);
        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
        if (blocking_finish)
            glFinish();
        else
            glFlush();
        checkGl("GFTT v2 dispatch");
    }

    void readbackCandidates(uint32_t &total_cands, float &max_val)
    {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, cand_buffer_);
        const size_t fast_bytes = sizeof(GpuCandHeader) +
                                  static_cast<size_t>(kFastMapCandidates) * sizeof(GpuCandidate);
        const void *mapped = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0,
                                              static_cast<GLsizeiptr>(fast_bytes),
                                              GL_MAP_READ_BIT);
        if (mapped == nullptr)
            throw std::runtime_error("failed to map RK GPU GFTT candidate buffer");

        GpuCandHeader hdr;
        std::memcpy(&hdr, mapped, sizeof(GpuCandHeader));
        total_cands = std::min(hdr.count, kMaxGpuCandidates);
        max_val = 0.0f;
        std::memcpy(&max_val, &hdr.max_bits, sizeof(float));

        host_cands_.resize(total_cands);
        const uint32_t copied = std::min(total_cands, kFastMapCandidates);
        if (copied > 0)
        {
            std::memcpy(host_cands_.data(),
                        static_cast<const uint8_t *>(mapped) + sizeof(GpuCandHeader),
                        static_cast<size_t>(copied) * sizeof(GpuCandidate));
        }
        if (glUnmapBuffer(GL_SHADER_STORAGE_BUFFER) != GL_TRUE)
            throw std::runtime_error("failed to unmap RK GPU GFTT candidate buffer");

        if (total_cands > kFastMapCandidates)
        {
            const size_t rem_offset = sizeof(GpuCandHeader) +
                                      static_cast<size_t>(kFastMapCandidates) * sizeof(GpuCandidate);
            const size_t rem_bytes = static_cast<size_t>(total_cands - kFastMapCandidates) * sizeof(GpuCandidate);
            const void *mapped2 = glMapBufferRange(GL_SHADER_STORAGE_BUFFER,
                                                   static_cast<GLintptr>(rem_offset),
                                                   static_cast<GLsizeiptr>(rem_bytes),
                                                   GL_MAP_READ_BIT);
            if (mapped2 == nullptr)
                throw std::runtime_error("failed to map remaining RK GPU GFTT candidates");
            std::memcpy(host_cands_.data() + kFastMapCandidates, mapped2, rem_bytes);
            if (glUnmapBuffer(GL_SHADER_STORAGE_BUFFER) != GL_TRUE)
                throw std::runtime_error("failed to unmap remaining RK GPU GFTT candidates");
        }
        checkGl("GFTT v2 readback");
    }

    static GLuint buildProgram(const char *source)
    {
        const GLuint shader = glCreateShader(GL_COMPUTE_SHADER);
        glShaderSource(shader, 1, &source, nullptr);
        glCompileShader(shader);
        GLint ok = GL_FALSE;
        glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
        if (ok != GL_TRUE)
        {
            GLint length = 0;
            glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &length);
            std::string log(static_cast<size_t>(std::max(length, 1)), '\0');
            glGetShaderInfoLog(shader, length, nullptr, &log[0]);
            glDeleteShader(shader);
            throw std::runtime_error("compute shader compile failed: " + log);
        }

        const GLuint program = glCreateProgram();
        glAttachShader(program, shader);
        glLinkProgram(program);
        glDeleteShader(shader);
        glGetProgramiv(program, GL_LINK_STATUS, &ok);
        if (ok != GL_TRUE)
        {
            GLint length = 0;
            glGetProgramiv(program, GL_INFO_LOG_LENGTH, &length);
            std::string log(static_cast<size_t>(std::max(length, 1)), '\0');
            glGetProgramInfoLog(program, length, nullptr, &log[0]);
            glDeleteProgram(program);
            throw std::runtime_error("compute program link failed: " + log);
        }
        return program;
    }

    static void checkGl(const char *where)
    {
        const GLenum code = glGetError();
        if (code != GL_NO_ERROR)
        {
            std::ostringstream s;
            s << where << " GL error 0x" << std::hex << code;
            throw std::runtime_error(s.str());
        }
    }

    void ensureInitialized()
    {
        if (initialized_)
            return;

        PFNEGLGETPLATFORMDISPLAYEXTPROC get_platform_display =
            reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(
                eglGetProcAddress("eglGetPlatformDisplayEXT"));
        if (get_platform_display == nullptr)
            throw std::runtime_error("eglGetPlatformDisplayEXT unavailable");
        display_ = get_platform_display(EGL_PLATFORM_SURFACELESS_MESA,
                                        EGL_DEFAULT_DISPLAY, nullptr);
        if (display_ == EGL_NO_DISPLAY || !eglInitialize(display_, nullptr, nullptr))
            throw std::runtime_error("surfaceless eglInitialize failed");
        if (!eglBindAPI(EGL_OPENGL_ES_API))
            throw std::runtime_error("eglBindAPI(EGL_OPENGL_ES_API) failed");

        const EGLint config_attrs[] = {
            EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
            EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
            EGL_NONE};
        EGLConfig config = nullptr;
        EGLint config_count = 0;
        if (!eglChooseConfig(display_, config_attrs, &config, 1, &config_count) || config_count == 0)
            throw std::runtime_error("no EGL OpenGL ES 3 config");
        const EGLint ctx_attrs[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
        context_ = eglCreateContext(display_, config, EGL_NO_CONTEXT, ctx_attrs);
        if (context_ == EGL_NO_CONTEXT ||
            !eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE, context_))
            throw std::runtime_error("EGL context creation failed");

        GLint max_groups = 0;
        glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_COUNT, 0, &max_groups);
        if (max_groups <= 0)
            throw std::runtime_error("OpenGL ES compute shaders unavailable");

        const GLubyte *renderer = glGetString(GL_RENDERER);
        const GLubyte *version = glGetString(GL_VERSION);
        renderer_ = renderer == nullptr ? "unknown" : reinterpret_cast<const char *>(renderer);
        const std::string version_str = version == nullptr ? "" : reinterpret_cast<const char *>(version);
        std::string r_low = renderer_;
        std::transform(r_low.begin(), r_low.end(), r_low.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (r_low.find("llvmpipe") != std::string::npos ||
            r_low.find("softpipe") != std::string::npos ||
            r_low.find("swrast") != std::string::npos ||
            r_low.find("lavapipe") != std::string::npos ||
            r_low.find("software rasterizer") != std::string::npos)
            throw std::runtime_error("software OpenGL renderer rejected: " + renderer_);
        if (version_str.find("OpenGL ES 3.1") == std::string::npos &&
            version_str.find("OpenGL ES 3.2") == std::string::npos)
            throw std::runtime_error("OpenGL ES 3.1+ required: " + version_str);

        static const char *fused_source = R"GLSL(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer InputBuffer {
    uint packed_src[];
};

layout(std430, binding = 1) buffer CandidateBuffer {
    uint cand_count;
    uint max_resp_bits;
    uvec2 cands[];
};

uniform int W;
uniform int H;
uniform float quality_level;
uniform uint max_cands;

shared float s_img[484];
shared float s_gx[400];
shared float s_gy[400];
shared float s_resp[324];
shared float s_max[256];
shared float s_thresh;
shared uint s_wg_count;
shared uint s_wg_base;

int rf(int v, int n) {
    if (n <= 1) return 0;
    v = v < 0 ? -v : (v >= n ? 2 * n - v - 2 : v);
    return clamp(v, 0, n - 1);
}

float loadPix(int x, int y) {
    x = rf(x, W);
    y = rf(y, H);
    int idx = y * W + x;
    uint w = packed_src[idx >> 2];
    uint sh = uint(idx & 3) * 8u;
    return float((w >> sh) & 0xFFu) * (1.0 / 255.0);
}

void main() {
    int tid = int(gl_LocalInvocationIndex);
    int lx = int(gl_LocalInvocationID.x);
    int ly = int(gl_LocalInvocationID.y);
    int tile_x = int(gl_WorkGroupID.x) * 16;
    int tile_y = int(gl_WorkGroupID.y) * 16;

    // 1. Load 22x22 tile of uint8 pixels into 1D shared memory (uniform loop count for Panfrost CFG)
    for (int k = 0; k < 2; ++k) {
        int i = tid + k * 256;
        if (i < 484) {
            int r = i / 22;
            int c = i - r * 22;
            s_img[i] = loadPix(tile_x - 3 + c, tile_y - 3 + r);
        }
    }
    memoryBarrierShared();
    barrier();

    // 2. Compute 20x20 Sobel 3x3 gradients in 1D shared memory
    for (int k = 0; k < 2; ++k) {
        int i = tid + k * 256;
        if (i < 400) {
            int r = i / 20;
            int c = i - r * 20;
            int ir = r + 1;
            int ic = c + 1;
            int row0 = (ir - 1) * 22 + ic;
            int row1 = ir * 22 + ic;
            int row2 = (ir + 1) * 22 + ic;
            float p00 = s_img[row0 - 1];
            float p01 = s_img[row0];
            float p02 = s_img[row0 + 1];
            float p10 = s_img[row1 - 1];
            float p12 = s_img[row1 + 1];
            float p20 = s_img[row2 - 1];
            float p21 = s_img[row2];
            float p22 = s_img[row2 + 1];
            s_gx[i] = (-p00 + p02 - 2.0 * p10 + 2.0 * p12 - p20 + p22);
            s_gy[i] = (-p00 - 2.0 * p01 - p02 + p20 + 2.0 * p21 + p22);
        }
    }
    memoryBarrierShared();
    barrier();

    // 3. Compute 18x18 Shi-Tomasi min-eigenvalue response (3x3 box sum)
    for (int k = 0; k < 2; ++k) {
        int i = tid + k * 256;
        if (i < 324) {
            int r = i / 18;
            int c = i - r * 18;
            int gr = r + 1;
            int gc = c + 1;
            float a = 0.0;
            float b = 0.0;
            float d = 0.0;
            for (int dy = -1; dy <= 1; ++dy) {
                int base = (gr + dy) * 20 + gc;
                for (int dx = -1; dx <= 1; ++dx) {
                    float gx = s_gx[base + dx];
                    float gy = s_gy[base + dx];
                    a += gx * gx;
                    b += gx * gy;
                    d += gy * gy;
                }
            }
            float tr = a + d;
            float diff = a - d;
            float disc = sqrt(max(diff * diff + 4.0 * b * b, 0.0));
            s_resp[i] = 0.5 * (tr - disc);
        }
    }
    memoryBarrierShared();
    barrier();

    // 4. Workgroup max reduction -> monotonic atomicMax for lossless early culling
    int x = tile_x + lx;
    int y = tile_y + ly;
    bool valid = (x >= 1 && x < W - 1 && y >= 1 && y < H - 1);
    float val = valid ? s_resp[(ly + 1) * 18 + (lx + 1)] : 0.0;
    s_max[tid] = val;
    if (tid == 0) {
        s_wg_count = 0u;
    }
    memoryBarrierShared();
    barrier();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_max[tid] = max(s_max[tid], s_max[tid + stride]);
        }
        memoryBarrierShared();
        barrier();
    }

    if (tid == 0) {
        uint cur_max_bits = 0u;
        if (s_max[0] > 0.0) {
            cur_max_bits = atomicMax(max_resp_bits, floatBitsToUint(s_max[0]));
            cur_max_bits = max(cur_max_bits, floatBitsToUint(s_max[0]));
        } else {
            cur_max_bits = atomicOr(max_resp_bits, 0u);
        }
        s_thresh = uintBitsToFloat(cur_max_bits) * quality_level;
    }
    memoryBarrierShared();
    barrier();

    // 5. 3x3 NMS + lossless early culling + workgroup-level atomic compaction
    bool is_cand = false;
    if (valid && val > max(1e-7, s_thresh)) {
        is_cand = true;
        int rr = ly + 1;
        int cc = lx + 1;
        for (int dy = -1; dy <= 1; ++dy) {
            int base = (rr + dy) * 18 + cc;
            for (int dx = -1; dx <= 1; ++dx) {
                if (s_resp[base + dx] > val) {
                    is_cand = false;
                }
            }
        }
    }

    uint local_idx = 0u;
    if (is_cand) {
        local_idx = atomicAdd(s_wg_count, 1u);
    }
    memoryBarrierShared();
    barrier();

    if (tid == 0 && s_wg_count > 0u) {
        s_wg_base = atomicAdd(cand_count, s_wg_count);
    }
    memoryBarrierShared();
    barrier();

    if (is_cand) {
        uint out_idx = s_wg_base + local_idx;
        if (out_idx < max_cands) {
            uint packed_xy = uint(x) | (uint(y) << 16u);
            cands[out_idx] = uvec2(packed_xy, floatBitsToUint(val));
        }
    }
}
)GLSL";

        fused_program_ = buildProgram(fused_source);
        loc_w_ = glGetUniformLocation(fused_program_, "W");
        loc_h_ = glGetUniformLocation(fused_program_, "H");
        loc_quality_ = glGetUniformLocation(fused_program_, "quality_level");
        loc_max_cands_ = glGetUniformLocation(fused_program_, "max_cands");
        initialized_ = true;
    }

    void ensureBuffers(int width, int height)
    {
        if (width == width_ && height == height_ && input_buffer_ != 0)
            return;
        if (input_buffer_ != 0)
        {
            const GLuint bufs[] = {input_buffer_, cand_buffer_};
            glDeleteBuffers(2, bufs);
            input_buffer_ = cand_buffer_ = 0;
        }
        if (width <= 0 || height <= 0)
            throw std::runtime_error("RK GPU GFTT image dimensions must be positive");
        const size_t pixel_count = static_cast<size_t>(width) * static_cast<size_t>(height);
        if (pixel_count > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::runtime_error("RK GPU GFTT image dimensions overflow");

        width_ = width;
        height_ = height;
        pixels_ = static_cast<int>(pixel_count);

        const size_t input_bytes = (pixel_count + 3u) & ~static_cast<size_t>(3u);
        const size_t cand_bytes = sizeof(GpuCandHeader) +
                                  static_cast<size_t>(kMaxGpuCandidates) * sizeof(GpuCandidate);

        glGenBuffers(1, &input_buffer_);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, input_buffer_);
        glBufferData(GL_SHADER_STORAGE_BUFFER, static_cast<GLsizeiptr>(input_bytes),
                     nullptr, GL_STREAM_DRAW);

        glGenBuffers(1, &cand_buffer_);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, cand_buffer_);
        glBufferData(GL_SHADER_STORAGE_BUFFER, static_cast<GLsizeiptr>(cand_bytes),
                     nullptr, GL_STREAM_READ);

        host_cands_.reserve(kFastMapCandidates);
        checkGl("GFTT v2 buffer allocation");
    }

    void selectPoints(const std::vector<cv::Point2f> *existing_pts,
                      const cv::Mat &mask,
                      float max_val,
                      int max_corners,
                      double quality_level,
                      double min_distance,
                      std::vector<cv::Point2f> &points)
    {
        points.clear();
        if (!std::isfinite(max_val) || max_val <= 0.0f || host_cands_.empty())
            return;

        const float threshold = max_val * static_cast<float>(quality_level);
        const bool has_mask = !mask.empty();

        // Compact surviving candidates above final threshold & unmasked
        size_t keep = 0;
        for (size_t i = 0; i < host_cands_.size(); ++i)
        {
            const GpuCandidate &c = host_cands_[i];
            if (c.val <= threshold)
                continue;
            if (has_mask)
            {
                const int x = static_cast<int>(c.xy & 0xFFFFu);
                const int y = static_cast<int>(c.xy >> 16u);
                if (mask.at<unsigned char>(y, x) == 0)
                    continue;
            }
            host_cands_[keep++] = c;
        }
        host_cands_.resize(keep);
        if (host_cands_.empty())
            return;

        std::sort(host_cands_.begin(), host_cands_.end(),
                  [](const GpuCandidate &a, const GpuCandidate &b)
                  {
                      if (a.val != b.val)
                          return a.val > b.val;
                      return a.xy < b.xy;
                  });

        const int cell_size = std::max(1, static_cast<int>(std::ceil(min_distance)));
        const int grid_w = 1 + (width_ - 1) / cell_size;
        const int grid_h = 1 + (height_ - 1) / cell_size;
        const size_t grid_cells = static_cast<size_t>(grid_w) * static_cast<size_t>(grid_h);

        grid_heads_.assign(grid_cells, -1);
        grid_pts_.clear();
        grid_next_.clear();
        const size_t est_pts = static_cast<size_t>(max_corners) +
                               (existing_pts ? existing_pts->size() : 0u);
        grid_pts_.reserve(est_pts);
        grid_next_.reserve(est_pts);

        auto insert_pt = [&](const cv::Point2f &pt)
        {
            const int cx = std::min(grid_w - 1, std::max(0, static_cast<int>(pt.x) / cell_size));
            const int cy = std::min(grid_h - 1, std::max(0, static_cast<int>(pt.y) / cell_size));
            const size_t gi = static_cast<size_t>(cy) * static_cast<size_t>(grid_w) +
                              static_cast<size_t>(cx);
            const int idx = static_cast<int>(grid_pts_.size());
            grid_pts_.push_back(pt);
            grid_next_.push_back(grid_heads_[gi]);
            grid_heads_[gi] = idx;
        };

        if (existing_pts != nullptr)
        {
            for (size_t i = 0; i < existing_pts->size(); ++i)
                insert_pt((*existing_pts)[i]);
        }

        const float min_dist_sq = static_cast<float>(min_distance * min_distance);
        points.reserve(static_cast<size_t>(max_corners));

        for (size_t i = 0; i < host_cands_.size(); ++i)
        {
            const float x = static_cast<float>(host_cands_[i].xy & 0xFFFFu);
            const float y = static_cast<float>(host_cands_[i].xy >> 16u);
            const int cx = static_cast<int>(x) / cell_size;
            const int cy = static_cast<int>(y) / cell_size;

            bool good = true;
            const int y0 = std::max(0, cy - 1);
            const int y1 = std::min(grid_h - 1, cy + 1);
            const int x0 = std::max(0, cx - 1);
            const int x1 = std::min(grid_w - 1, cx + 1);
            for (int gy = y0; gy <= y1 && good; ++gy)
            {
                const size_t row_off = static_cast<size_t>(gy) * static_cast<size_t>(grid_w);
                for (int gx = x0; gx <= x1 && good; ++gx)
                {
                    for (int p = grid_heads_[row_off + static_cast<size_t>(gx)]; p >= 0; p = grid_next_[p])
                    {
                        const float dx = x - grid_pts_[p].x;
                        const float dy = y - grid_pts_[p].y;
                        if (dx * dx + dy * dy < min_dist_sq)
                        {
                            good = false;
                            break;
                        }
                    }
                }
            }
            if (!good)
                continue;

            const cv::Point2f pt(x, y);
            points.push_back(pt);
            insert_pt(pt);
            if (static_cast<int>(points.size()) >= max_corners)
                break;
        }
    }

    EGLDisplay display_ = EGL_NO_DISPLAY;
    EGLContext context_ = EGL_NO_CONTEXT;
    GLuint fused_program_ = 0;
    GLuint input_buffer_ = 0;
    GLuint cand_buffer_ = 0;
    GLint loc_w_ = -1;
    GLint loc_h_ = -1;
    GLint loc_quality_ = -1;
    GLint loc_max_cands_ = -1;
    int width_ = 0;
    int height_ = 0;
    int pixels_ = 0;
    bool initialized_ = false;
    bool async_pending_ = false;
    double async_upload_ms_ = 0.0;
    std::string renderer_;
    std::vector<uint8_t> packed_staging_;
    std::vector<GpuCandidate> host_cands_;
    std::vector<int> grid_heads_;
    std::vector<cv::Point2f> grid_pts_;
    std::vector<int> grid_next_;
#else
    void shutdown() {}
    bool submitAsync(const cv::Mat &, double, std::string &error)
    {
        error = "VINS was built without EGL/OpenGL ES 3.1 support";
        return false;
    }
    bool finishAsync(const std::vector<cv::Point2f> *, const cv::Mat &, int, double, double,
                     std::vector<cv::Point2f> &, RkGpuGfttTiming &, std::string &error)
    {
        error = "VINS was built without EGL/OpenGL ES 3.1 support";
        return false;
    }
    void discardAsync() {}
    bool run(const cv::Mat &, const std::vector<cv::Point2f> *, const cv::Mat &,
             int, double, double, std::vector<cv::Point2f> &, RkGpuGfttTiming &,
             std::string &error)
    {
        error = "VINS was built without EGL/OpenGL ES 3.1 support";
        return false;
    }
    std::string renderer() const { return "unavailable"; }
#endif
};

RkGpuGftt::RkGpuGftt() : impl_(new Impl) {}
RkGpuGftt::~RkGpuGftt() = default;

bool RkGpuGftt::detect(const cv::Mat &image,
                       const cv::Mat &mask,
                       int max_corners,
                       double quality_level,
                       double min_distance,
                       std::vector<cv::Point2f> &points,
                       RkGpuGfttTiming &timing,
                       std::string &error)
{
    points.clear();
    timing = RkGpuGfttTiming();
    error.clear();
    return impl_->run(image, nullptr, mask, max_corners, quality_level,
                      min_distance, points, timing, error);
}

bool RkGpuGftt::detectWithExistingPoints(const cv::Mat &image,
                                         const std::vector<cv::Point2f> &existing_pts,
                                         const cv::Mat &optional_mask,
                                         int max_corners,
                                         double quality_level,
                                         double min_distance,
                                         std::vector<cv::Point2f> &points,
                                         RkGpuGfttTiming &timing,
                                         std::string &error)
{
    points.clear();
    timing = RkGpuGfttTiming();
    error.clear();
    return impl_->run(image, &existing_pts, optional_mask, max_corners, quality_level,
                      min_distance, points, timing, error);
}

bool RkGpuGftt::submitAsync(const cv::Mat &image,
                            double quality_level,
                            std::string &error)
{
    error.clear();
    return impl_->submitAsync(image, quality_level, error);
}

bool RkGpuGftt::finishAsync(const std::vector<cv::Point2f> *existing_pts,
                            const cv::Mat &optional_mask,
                            int max_corners,
                            double quality_level,
                            double min_distance,
                            std::vector<cv::Point2f> &points,
                            RkGpuGfttTiming &timing,
                            std::string &error)
{
    points.clear();
    timing = RkGpuGfttTiming();
    error.clear();
    return impl_->finishAsync(existing_pts, optional_mask, max_corners, quality_level,
                              min_distance, points, timing, error);
}

void RkGpuGftt::discardAsync()
{
    impl_->discardAsync();
}

std::string RkGpuGftt::renderer() const
{
    return impl_->renderer();
}

void RkGpuGftt::shutdown()
{
    impl_->shutdown();
}
