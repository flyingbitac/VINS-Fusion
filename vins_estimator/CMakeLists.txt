cmake_minimum_required(VERSION 3.8)
project(vins)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -Wall -g")

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(camera_models REQUIRED)
find_package(OpenCV 4 REQUIRED)
find_package(Ceres REQUIRED)
find_package(Eigen3 REQUIRED)

option(VINS_ENABLE_RKGPU "Build the optional RK3588 OpenGL ES GFTT backend" ON)
set(RKGPU_LIBRARIES "")
set(RKGPU_INCLUDE_DIRS "")
if(VINS_ENABLE_RKGPU)
  find_path(EGL_INCLUDE_DIR EGL/egl.h)
  find_path(GLES3_INCLUDE_DIR GLES3/gl31.h)
  find_library(EGL_LIBRARY EGL)
  find_library(GLESV2_LIBRARY GLESv2)
  if(EGL_INCLUDE_DIR AND GLES3_INCLUDE_DIR AND EGL_LIBRARY AND GLESV2_LIBRARY)
    add_compile_definitions(VINS_HAS_RKGPU=1)
    set(RKGPU_INCLUDE_DIRS ${EGL_INCLUDE_DIR} ${GLES3_INCLUDE_DIR})
    set(RKGPU_LIBRARIES ${EGL_LIBRARY} ${GLESV2_LIBRARY})
    message(STATUS "RK GPU GFTT backend enabled")
  else()
    message(WARNING "EGL/GLES3 development files not found; building CPU-only frontend")
  endif()
endif()

add_library(vins_lib SHARED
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
  src/featureTracker/rkgpu_gftt.cpp
)

target_include_directories(vins_lib PUBLIC
  ${OpenCV_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
  ${RKGPU_INCLUDE_DIRS}
)

ament_target_dependencies(vins_lib
  rclcpp
  std_msgs
  sensor_msgs
  geometry_msgs
  nav_msgs
  visualization_msgs
  cv_bridge
  tf2_ros
  camera_models
)

target_link_libraries(vins_lib
  ${OpenCV_LIBS}
  Ceres::ceres
  ${RKGPU_LIBRARIES}
)

add_executable(vins_node src/rosNodeTest.cpp)
target_link_libraries(vins_node vins_lib)

install(TARGETS vins_lib
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(TARGETS vins_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch/
  DESTINATION share/${PROJECT_NAME}/launch
)

install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../config/
  DESTINATION share/${PROJECT_NAME}/config
)

ament_package()
