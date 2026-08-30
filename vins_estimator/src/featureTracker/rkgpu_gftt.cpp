#include "rkgpu_gftt.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cctype>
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

double elapsedMilliseconds(const Clock::time_point &start, const Clock::time_point &end)
{
    return std::chrono::duration<double, std::milli>(end - start).count();
}
#endif
}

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
        if (context_current && input_buffer_ != 0)
        {
            const GLuint buffers[] = {input_buffer_, gradient_buffer_, response_buffer_};
            glDeleteBuffers(3, buffers);
        }
        if (context_current && sobel_program_ != 0)
            glDeleteProgram(sobel_program_);
        if (context_current && response_program_ != 0)
            glDeleteProgram(response_program_);
        if (context_current)
            eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        if (display_ != EGL_NO_DISPLAY && context_ != EGL_NO_CONTEXT)
            eglDestroyContext(display_, context_);
        if (display_ != EGL_NO_DISPLAY)
            eglTerminate(display_);
        eglReleaseThread();

        display_ = EGL_NO_DISPLAY;
        context_ = EGL_NO_CONTEXT;
        sobel_program_ = response_program_ = 0;
        input_buffer_ = gradient_buffer_ = response_buffer_ = 0;
        width_ = height_ = pixels_ = 0;
        initialized_ = false;
        renderer_.clear();
        input_.clear();
        response_.clear();
    }

    bool run(const cv::Mat &image,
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

            const Clock::time_point total_start = Clock::now();
            const Clock::time_point response_start = total_start;
            for (int i = 0; i < pixels_; ++i)
                input_[i] = static_cast<float>(image.data[i]) / 255.0f;

            glBindBuffer(GL_SHADER_STORAGE_BUFFER, input_buffer_);
            glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(float) * pixels_, input_.data());
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, input_buffer_);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, gradient_buffer_);
            glUseProgram(sobel_program_);
            glUniform1i(glGetUniformLocation(sobel_program_, "W"), width_);
            glUniform1i(glGetUniformLocation(sobel_program_, "H"), height_);
            glDispatchCompute((width_ - 1) / 16 + 1, (height_ - 1) / 16 + 1, 1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, response_buffer_);
            glUseProgram(response_program_);
            glUniform1i(glGetUniformLocation(response_program_, "W"), width_);
            glUniform1i(glGetUniformLocation(response_program_, "H"), height_);
            glDispatchCompute((width_ - 1) / 16 + 1, (height_ - 1) / 16 + 1, 1);
            glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
            glFinish();
            checkGl("GFTT dispatch");

            glBindBuffer(GL_SHADER_STORAGE_BUFFER, response_buffer_);
            void *mapped = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0,
                                            sizeof(float) * pixels_, GL_MAP_READ_BIT);
            if (mapped == nullptr)
                throw std::runtime_error("failed to map RK GPU response buffer");
            std::memcpy(response_.data(), mapped, sizeof(float) * pixels_);
            if (glUnmapBuffer(GL_SHADER_STORAGE_BUFFER) != GL_TRUE)
                throw std::runtime_error("failed to unmap RK GPU response buffer");
            checkGl("GFTT readback");
            const Clock::time_point response_end = Clock::now();

            const Clock::time_point selection_start = response_end;
            selectPoints(mask, max_corners, quality_level, min_distance, points);
            const Clock::time_point selection_end = Clock::now();

            timing.response_ms = elapsedMilliseconds(response_start, response_end);
            timing.selection_ms = elapsedMilliseconds(selection_start, selection_end);
            timing.total_ms = elapsedMilliseconds(total_start, selection_end);
            return true;
        }
        catch (const std::exception &exception)
        {
            error = exception.what();
            return false;
        }
    }

    std::string renderer() const { return renderer_; }

private:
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
            std::ostringstream stream;
            stream << where << " GL error 0x" << std::hex << code;
            throw std::runtime_error(stream.str());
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

        const EGLint config_attributes[] = {
            EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
            EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
            EGL_NONE};
        EGLConfig config = nullptr;
        EGLint config_count = 0;
        if (!eglChooseConfig(display_, config_attributes, &config, 1, &config_count) || config_count == 0)
            throw std::runtime_error("no EGL OpenGL ES 3 config");
        const EGLint context_attributes[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
        context_ = eglCreateContext(display_, config, EGL_NO_CONTEXT, context_attributes);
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
        const std::string version_string = version == nullptr ? "" : reinterpret_cast<const char *>(version);
        std::string renderer_lower = renderer_;
        std::transform(renderer_lower.begin(), renderer_lower.end(), renderer_lower.begin(),
                       [](unsigned char character) { return static_cast<char>(std::tolower(character)); });
        if (renderer_lower.find("llvmpipe") != std::string::npos ||
            renderer_lower.find("softpipe") != std::string::npos ||
            renderer_lower.find("swrast") != std::string::npos ||
            renderer_lower.find("lavapipe") != std::string::npos ||
            renderer_lower.find("software rasterizer") != std::string::npos)
            throw std::runtime_error("software OpenGL renderer rejected: " + renderer_);
        if (version_string.find("OpenGL ES 3.1") == std::string::npos &&
            version_string.find("OpenGL ES 3.2") == std::string::npos)
            throw std::runtime_error("OpenGL ES 3.1+ required: " + version_string);

        static const char *sobel_source = R"GLSL(#version 310 es
layout(local_size_x=16, local_size_y=16) in;
layout(std430, binding=0) readonly buffer InputBuffer { float src[]; };
layout(std430, binding=1) writeonly buffer GradientBuffer { vec2 grad[]; };
uniform int W; uniform int H;
int rf(int v,int n){if(n<=1)return 0;v=v<0?-v:(v>=n?2*n-v-2:v);return clamp(v,0,n-1);}
float p(int x,int y){x=rf(x,W);y=rf(y,H);return src[y*W+x];}
void main(){
  int x=int(gl_GlobalInvocationID.x),y=int(gl_GlobalInvocationID.y);if(x>=W||y>=H)return;
  float gx=-p(x-1,y-1)+p(x+1,y-1)-2.0*p(x-1,y)+2.0*p(x+1,y)-p(x-1,y+1)+p(x+1,y+1);
  float gy=-p(x-1,y-1)-2.0*p(x,y-1)-p(x+1,y-1)+p(x-1,y+1)+2.0*p(x,y+1)+p(x+1,y+1);
  grad[y*W+x]=vec2(gx,gy);
})GLSL";
        static const char *response_source = R"GLSL(#version 310 es
layout(local_size_x=16, local_size_y=16) in;
layout(std430, binding=1) readonly buffer GradientBuffer { vec2 grad[]; };
layout(std430, binding=2) writeonly buffer ResponseBuffer { float response[]; };
uniform int W; uniform int H;
int rf(int v,int n){if(n<=1)return 0;v=v<0?-v:(v>=n?2*n-v-2:v);return clamp(v,0,n-1);}
vec2 g(int x,int y){x=rf(x,W);y=rf(y,H);return grad[y*W+x];}
void main(){
  int x=int(gl_GlobalInvocationID.x),y=int(gl_GlobalInvocationID.y);if(x>=W||y>=H)return;
  float a=0.0,b=0.0,c=0.0;
  for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx){vec2 v=g(x+dx,y+dy);a+=v.x*v.x;b+=v.x*v.y;c+=v.y*v.y;}
  a/=9.0;b/=9.0;c/=9.0;float tr=a+c;float disc=sqrt(max((a-c)*(a-c)+4.0*b*b,0.0));
  response[y*W+x]=0.5*(tr-disc);
})GLSL";

        sobel_program_ = buildProgram(sobel_source);
        response_program_ = buildProgram(response_source);
        initialized_ = true;
    }

    void ensureBuffers(int width, int height)
    {
        if (width == width_ && height == height_ && input_buffer_ != 0)
            return;
        if (input_buffer_ != 0)
        {
            const GLuint buffers[] = {input_buffer_, gradient_buffer_, response_buffer_};
            glDeleteBuffers(3, buffers);
            input_buffer_ = gradient_buffer_ = response_buffer_ = 0;
        }
        if (width <= 0 || height <= 0)
            throw std::runtime_error("RK GPU GFTT image dimensions must be positive");
        const size_t pixel_count = static_cast<size_t>(width) * static_cast<size_t>(height);
        if (pixel_count > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::runtime_error("RK GPU GFTT image dimensions overflow shader indexing");
        const size_t response_bytes = pixel_count * sizeof(float);
        const size_t gradient_bytes = response_bytes * 2;
        GLint64 maximum_ssbo_bytes = 0;
        glGetInteger64v(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &maximum_ssbo_bytes);
        if (maximum_ssbo_bytes <= 0 ||
            gradient_bytes > static_cast<size_t>(maximum_ssbo_bytes))
            throw std::runtime_error("RK GPU GFTT buffers exceed GL_MAX_SHADER_STORAGE_BLOCK_SIZE");

        width_ = width;
        height_ = height;
        pixels_ = static_cast<int>(pixel_count);
        input_.assign(static_cast<size_t>(pixels_), 0.0f);
        response_.assign(static_cast<size_t>(pixels_), 0.0f);

        glGenBuffers(1, &input_buffer_);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, input_buffer_);
        glBufferData(GL_SHADER_STORAGE_BUFFER, response_bytes, nullptr, GL_STREAM_DRAW);
        glGenBuffers(1, &gradient_buffer_);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, gradient_buffer_);
        glBufferData(GL_SHADER_STORAGE_BUFFER, gradient_bytes, nullptr, GL_STREAM_DRAW);
        glGenBuffers(1, &response_buffer_);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, response_buffer_);
        glBufferData(GL_SHADER_STORAGE_BUFFER, response_bytes, nullptr, GL_STREAM_DRAW);
        checkGl("GFTT buffer allocation");
    }

    void selectPoints(const cv::Mat &mask,
                      int max_corners,
                      double quality_level,
                      double min_distance,
                      std::vector<cv::Point2f> &points) const
    {
        float maximum = 0.0f;
        for (int y = 1; y < height_ - 1; ++y)
            for (int x = 1; x < width_ - 1; ++x)
                if (mask.empty() || mask.at<unsigned char>(y, x) != 0)
                {
                    const float value = response_[y * width_ + x];
                    if (!std::isfinite(value))
                        throw std::runtime_error("non-finite RK GPU GFTT response");
                    maximum = std::max(maximum, value);
                }
        if (maximum <= 0.0f)
        {
            points.clear();
            return;
        }
        const float threshold = maximum * static_cast<float>(quality_level);
        std::vector<int> candidates;
        candidates.reserve(static_cast<size_t>(pixels_ / 32));
        for (int y = 1; y < height_ - 1; ++y)
            for (int x = 1; x < width_ - 1; ++x)
            {
                if (!mask.empty() && mask.at<unsigned char>(y, x) == 0)
                    continue;
                const int index = y * width_ + x;
                const float value = response_[index];
                if (value <= threshold)
                    continue;
                bool local_maximum = true;
                for (int dy = -1; dy <= 1 && local_maximum; ++dy)
                    for (int dx = -1; dx <= 1; ++dx)
                        if (response_[(y + dy) * width_ + x + dx] > value)
                        {
                            local_maximum = false;
                            break;
                        }
                if (local_maximum)
                    candidates.push_back(index);
            }
        std::stable_sort(candidates.begin(), candidates.end(),
                         [this](int lhs, int rhs)
                         { return response_[lhs] > response_[rhs]; });

        points.clear();
        const int cell_size = std::max(1, static_cast<int>(std::ceil(min_distance)));
        const int grid_width = 1 + (width_ - 1) / cell_size;
        const int grid_height = 1 + (height_ - 1) / cell_size;
        const size_t grid_width_size = static_cast<size_t>(grid_width);
        const size_t grid_height_size = static_cast<size_t>(grid_height);
        if (grid_width_size > std::numeric_limits<size_t>::max() / grid_height_size)
            throw std::runtime_error("RK GPU GFTT selection grid size overflow");
        std::vector<std::vector<cv::Point2f>> grid(grid_width_size * grid_height_size);
        const double min_distance_squared = min_distance * min_distance;
        for (size_t candidate_index = 0; candidate_index < candidates.size(); ++candidate_index)
        {
            const int index = candidates[candidate_index];
            const int x = index % width_;
            const int y = index / width_;
            const int cell_x = x / cell_size;
            const int cell_y = y / cell_size;
            bool good = true;
            for (int gy = std::max(0, cell_y - 1); gy <= std::min(grid_height - 1, cell_y + 1) && good; ++gy)
                for (int gx = std::max(0, cell_x - 1); gx <= std::min(grid_width - 1, cell_x + 1) && good; ++gx)
                {
                    const size_t grid_index = static_cast<size_t>(gy) * grid_width_size +
                                              static_cast<size_t>(gx);
                    const std::vector<cv::Point2f> &cell = grid[grid_index];
                    for (size_t point_index = 0; point_index < cell.size(); ++point_index)
                    {
                        const double dx = static_cast<double>(x) - cell[point_index].x;
                        const double dy = static_cast<double>(y) - cell[point_index].y;
                        if (dx * dx + dy * dy < min_distance_squared)
                        {
                            good = false;
                            break;
                        }
                    }
                }
            if (!good)
                continue;
            const cv::Point2f point(static_cast<float>(x), static_cast<float>(y));
            points.push_back(point);
            const size_t grid_index = static_cast<size_t>(cell_y) * grid_width_size +
                                      static_cast<size_t>(cell_x);
            grid[grid_index].push_back(point);
            if (static_cast<int>(points.size()) >= max_corners)
                break;
        }
    }

    EGLDisplay display_ = EGL_NO_DISPLAY;
    EGLContext context_ = EGL_NO_CONTEXT;
    GLuint sobel_program_ = 0;
    GLuint response_program_ = 0;
    GLuint input_buffer_ = 0;
    GLuint gradient_buffer_ = 0;
    GLuint response_buffer_ = 0;
    int width_ = 0;
    int height_ = 0;
    int pixels_ = 0;
    bool initialized_ = false;
    std::string renderer_;
    std::vector<float> input_;
    std::vector<float> response_;
#else
    void shutdown() {}
    bool run(const cv::Mat &, const cv::Mat &, int, double, double,
             std::vector<cv::Point2f> &, RkGpuGfttTiming &, std::string &error)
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
    return impl_->run(image, mask, max_corners, quality_level,
                      min_distance, points, timing, error);
}

std::string RkGpuGftt::renderer() const
{
    return impl_->renderer();
}

void RkGpuGftt::shutdown()
{
    impl_->shutdown();
}
