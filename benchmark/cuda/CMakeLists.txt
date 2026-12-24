cmake_minimum_required(VERSION 3.14)
project(cuda_undistortion_benchmark C CXX)  # C: some dependencies look for MPI

# The checkout of autoware_universe whose CUDA preprocessor is measured. Its sources are compiled
# into the benchmark, with the compiler flags of the package but for one GPU architecture only.
set(UNIVERSE_SRC "" CACHE PATH "Checkout of autoware_universe to measure")
set(GPU_ARCH "" CACHE STRING "GPU architecture to compile for, e.g. 110 for the DRIVE Thor")
set(PACKAGE_DIR "${UNIVERSE_SRC}/sensing/autoware_cuda_pointcloud_preprocessor")
if(NOT EXISTS "${PACKAGE_DIR}/src/cuda_pointcloud_preprocessor/undistort_kernels.cu")
  message(FATAL_ERROR "UNIVERSE_SRC must point to a checkout of autoware_universe")
endif()
if(NOT GPU_ARCH)
  message(FATAL_ERROR "GPU_ARCH must be set")
endif()

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)

find_package(CUDA REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(Threads REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(autoware_point_types REQUIRED)
find_package(autoware_cuda_utils REQUIRED)
find_package(cuda_blackboard REQUIRED)

include_directories(
  "${PACKAGE_DIR}/include"
  "${UNIVERSE_SRC}/sensing/autoware_pointcloud_preprocessor/include"
  SYSTEM
  ${CUDA_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
)
foreach(target
    ${rclcpp_TARGETS} ${geometry_msgs_TARGETS} ${sensor_msgs_TARGETS} ${tf2_TARGETS}
    ${cuda_blackboard_TARGETS} ${autoware_cuda_utils_TARGETS} ${autoware_point_types_TARGETS})
  include_directories(SYSTEM $<TARGET_PROPERTY:${target},INTERFACE_INCLUDE_DIRECTORIES>)
endforeach()
include_directories(SYSTEM
  ${rclcpp_INCLUDE_DIRS} ${geometry_msgs_INCLUDE_DIRS} ${sensor_msgs_INCLUDE_DIRS}
  ${tf2_INCLUDE_DIRS} ${cuda_blackboard_INCLUDE_DIRS} ${autoware_cuda_utils_INCLUDE_DIRS}
  ${autoware_point_types_INCLUDE_DIRS})

# `main` prepares a list of twist structs, the motion table replaces it
file(READ "${PACKAGE_DIR}/include/autoware/cuda_pointcloud_preprocessor/undistort_kernels.hpp" api)
if(api MATCHES "setupTwist2DStructs")
  add_definitions(-DUSES_TWIST_STRUCTS)
endif()

list(APPEND CUDA_NVCC_FLAGS "--expt-relaxed-constexpr -diag-suppress 20012 --extended-lambda")
list(APPEND CUDA_NVCC_FLAGS "-gencode arch=compute_${GPU_ARCH},code=sm_${GPU_ARCH}")

set(KERNELS "${PACKAGE_DIR}/src/cuda_pointcloud_preprocessor")
cuda_add_executable(cuda_undistortion_benchmark
  benchmark_cuda.cu
  "${KERNELS}/cuda_pointcloud_preprocessor.cu"
  "${KERNELS}/common_kernels.cu"
  "${KERNELS}/outlier_kernels.cu"
  "${KERNELS}/undistort_kernels.cu"
)
target_link_libraries(cuda_undistortion_benchmark
  ${CUDA_LIBRARIES}
  ${rclcpp_TARGETS} ${geometry_msgs_TARGETS} ${sensor_msgs_TARGETS} ${tf2_TARGETS}
  ${cuda_blackboard_LIBRARIES}
  Threads::Threads
)
