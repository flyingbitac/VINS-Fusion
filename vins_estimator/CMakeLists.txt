cmake_minimum_required(VERSION 3.16)
project(vins)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CheckCXXCompilerFlag)
set(VINS_OPT_FLAGS "-O3 -DNDEBUG -fno-math-errno -fno-trapping-math -Wall")
set(VINS_ARM64_CPU "cortex-a55" CACHE STRING "Target ARM64 CPU for -mcpu/-mtune (empty to disable, e.g. cortex-a55 for RK3566 or native)")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$" AND NOT VINS_ARM64_CPU STREQUAL "")
  check_cxx_compiler_flag("-mcpu=${VINS_ARM64_CPU}" HAS_MCPU_TARGET)
  if(HAS_MCPU_TARGET)
    set(VINS_OPT_FLAGS "${VINS_OPT_FLAGS} -mcpu=${VINS_ARM64_CPU} -mtune=${VINS_ARM64_CPU}")
  endif()
endif()
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} ${VINS_OPT_FLAGS}")

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(image_transport REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(camera_models REQUIRED)
find_package(OpenCV REQUIRED)
find_package(Ceres REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(Threads REQUIRED)

# Optional Mali-G52 / OpenGL ES 3.1 headless compute frontend (auto-enabled on aarch64)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  set(VINS_ENABLE_RKGPU_DEFAULT ON)
else()
  set(VINS_ENABLE_RKGPU_DEFAULT OFF)
endif()
option(VINS_ENABLE_RKGPU "Enable Mali-G52 headless EGL/GLES3.1 GPU GFTT acceleration" ${VINS_ENABLE_RKGPU_DEFAULT})

set(VINS_RKGPU_LIBS "")
set(VINS_RKGPU_DEFS "")
if(VINS_ENABLE_RKGPU)
  find_path(EGL_INCLUDE_DIR EGL/egl.h)
  find_path(GLES3_INCLUDE_DIR GLES3/gl31.h)
  find_library(EGL_LIBRARY NAMES EGL)
  find_library(GLESV2_LIBRARY NAMES GLESv2)
  if(EGL_INCLUDE_DIR AND GLES3_INCLUDE_DIR AND EGL_LIBRARY AND GLESV2_LIBRARY)
    message(STATUS "VINS-Fusion: Mali-G52 EGL/GLES3.1 GPU GFTT ENABLED (${EGL_LIBRARY}, ${GLESV2_LIBRARY})")
    list(APPEND VINS_RKGPU_LIBS ${EGL_LIBRARY} ${GLESV2_LIBRARY})
    list(APPEND VINS_RKGPU_DEFS VINS_HAS_RKGPU=1)
  else()
    message(STATUS "VINS-Fusion: EGL/GLES3.1 headers/libs not found; building CPU-only NEON frontend")
  endif()
else()
  message(STATUS "VINS-Fusion: VINS_ENABLE_RKGPU=OFF; building CPU-only frontend")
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

target_compile_definitions(vins_lib PUBLIC ${VINS_RKGPU_DEFS})
target_include_directories(vins_lib PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
  ${OpenCV_INCLUDE_DIRS}
  ${CERES_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
)
if(EGL_INCLUDE_DIR)
  target_include_directories(vins_lib PRIVATE ${EGL_INCLUDE_DIR} ${GLES3_INCLUDE_DIR})
endif()

ament_target_dependencies(vins_lib
  rclcpp
  std_msgs
  sensor_msgs
  nav_msgs
  geometry_msgs
  visualization_msgs
  builtin_interfaces
  cv_bridge
  image_transport
  tf2
  tf2_ros
  camera_models
)
target_link_libraries(vins_lib
  ${OpenCV_LIBS}
  ${CERES_LIBRARIES}
  ${VINS_RKGPU_LIBS}
  Threads::Threads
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

install(DIRECTORY ../config/
  DESTINATION share/${PROJECT_NAME}/config
)

if(BUILD_TESTING)
  enable_testing()
  add_executable(test_l1_math test/test_l1_math.cpp)
  target_link_libraries(test_l1_math vins_lib)
  add_test(NAME test_l1_math COMMAND test_l1_math)

  add_executable(test_fast_gftt test/test_fast_gftt.cpp)
  target_include_directories(test_fast_gftt PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(test_fast_gftt ${OpenCV_LIBS})
  add_test(NAME test_fast_gftt COMMAND test_fast_gftt)

  add_executable(test_fast_pyrlk test/test_fast_pyrlk.cpp)
  target_include_directories(test_fast_pyrlk PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(test_fast_pyrlk ${OpenCV_LIBS})
  add_test(NAME test_fast_pyrlk COMMAND test_fast_pyrlk)
endif()

ament_package()
