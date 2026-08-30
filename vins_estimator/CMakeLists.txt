cmake_minimum_required(VERSION 2.8.3)
project(vins)

set(CMAKE_BUILD_TYPE "Release")
set(CMAKE_CXX_STANDARD 11)
#-DEIGEN_USE_MKL_ALL")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -Wall -g")

find_package(catkin REQUIRED COMPONENTS
    roscpp
    std_msgs
    geometry_msgs
    nav_msgs
    tf
    cv_bridge
    camera_models
    image_transport)

find_package(OpenCV 4 REQUIRED)

option(VINS_ENABLE_RKGPU "Build the optional RK3588 OpenGL ES GFTT backend" ON)
set(RKGPU_LIBRARIES "")
if(VINS_ENABLE_RKGPU)
    find_path(EGL_INCLUDE_DIR EGL/egl.h)
    find_path(GLES3_INCLUDE_DIR GLES3/gl31.h)
    find_library(EGL_LIBRARY EGL)
    find_library(GLESV2_LIBRARY GLESv2)
    if(EGL_INCLUDE_DIR AND GLES3_INCLUDE_DIR AND EGL_LIBRARY AND GLESV2_LIBRARY)
        add_definitions(-DVINS_HAS_RKGPU=1)
        include_directories(${EGL_INCLUDE_DIR} ${GLES3_INCLUDE_DIR})
        set(RKGPU_LIBRARIES ${EGL_LIBRARY} ${GLESV2_LIBRARY})
        message(STATUS "RK GPU GFTT backend enabled")
    else()
        message(WARNING "EGL/GLES3 development files not found; building CPU-only frontend")
    endif()
endif()

# message(WARNING "OpenCV_VERSION: ${OpenCV_VERSION}")

find_package(Ceres REQUIRED)

include_directories(${catkin_INCLUDE_DIRS} ${CERES_INCLUDE_DIRS})

set(CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake)
find_package(Eigen3)
include_directories(
  ${catkin_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
)

catkin_package()

add_library(vins_lib
    src/estimator/parameters.cpp
    src/estimator/estimator.cpp
    src/estimator/feature_manager.cpp
    src/factor/pose_local_parameterization.cpp
    src/factor/projectionTwoFrameOneCamFactor.cpp
    src/factor/projectionTwoFrameTwoCamFactor.cpp
    src/factor/projectionOneFrameTwoCamFactor.cpp
    src/factor/marginalization_factor.cpp
    src/utility/utility.cpp
    src/utility/visualization.cpp
    src/utility/CameraPoseVisualization.cpp
    src/initial/solve_5pts.cpp
    src/initial/initial_aligment.cpp
    src/initial/initial_sfm.cpp
    src/initial/initial_ex_rotation.cpp
    src/featureTracker/feature_tracker.cpp
    src/featureTracker/rkgpu_gftt.cpp)
target_link_libraries(vins_lib ${catkin_LIBRARIES} ${OpenCV_LIBS} ${CERES_LIBRARIES} ${RKGPU_LIBRARIES})


add_executable(vins_node src/rosNodeTest.cpp)
target_link_libraries(vins_node vins_lib) 

add_executable(kitti_odom_test src/KITTIOdomTest.cpp)
target_link_libraries(kitti_odom_test vins_lib) 

add_executable(kitti_gps_test src/KITTIGPSTest.cpp)
target_link_libraries(kitti_gps_test vins_lib) 

add_executable(rkgpu_gftt_benchmark src/featureTracker/rkgpu_gftt_benchmark.cpp)
target_link_libraries(rkgpu_gftt_benchmark vins_lib)

