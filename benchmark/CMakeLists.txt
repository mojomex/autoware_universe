cmake_minimum_required(VERSION 3.14)
project(distortion_corrector_benchmark C CXX)  # C: some dependencies look for MPI

# The checkout of autoware_universe whose distortion corrector is measured. Its sources are
# compiled into the benchmark, so that nothing but the corrector differs between two builds.
set(UNIVERSE_SRC "" CACHE PATH "Checkout of autoware_universe to measure")
set(PACKAGE_DIR "${UNIVERSE_SRC}/sensing/autoware_pointcloud_preprocessor")
if(NOT EXISTS "${PACKAGE_DIR}/src/distortion_corrector/distortion_corrector.cpp")
  message(FATAL_ERROR "UNIVERSE_SRC must point to a checkout of autoware_universe")
endif()

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Eigen3 REQUIRED)
find_package(Sophus QUIET)  # only used by the corrector before the motion table
find_package(tl_expected REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(autoware_point_types REQUIRED)
find_package(autoware_utils REQUIRED)
find_package(autoware_utils_math REQUIRED)

add_executable(distortion_corrector_benchmark
  benchmark.cpp
  "${PACKAGE_DIR}/src/distortion_corrector/distortion_corrector.cpp"
  "${PACKAGE_DIR}/src/utility/memory.cpp"
)
target_include_directories(distortion_corrector_benchmark PRIVATE "${PACKAGE_DIR}/include")
target_include_directories(distortion_corrector_benchmark SYSTEM PRIVATE
  ${autoware_point_types_INCLUDE_DIRS}
  ${autoware_utils_INCLUDE_DIRS}
  ${autoware_utils_math_INCLUDE_DIRS}
  ${tf2_INCLUDE_DIRS}
)
target_link_libraries(distortion_corrector_benchmark PRIVATE
  Eigen3::Eigen
  tl_expected::tl_expected
  ${builtin_interfaces_TARGETS}
  ${geometry_msgs_TARGETS}
  ${sensor_msgs_TARGETS}
  ${autoware_utils_math_LIBRARIES}
  ${autoware_point_types_LIBRARIES}
)
if(Sophus_FOUND)
  target_link_libraries(distortion_corrector_benchmark PRIVATE Sophus::Sophus)
endif()
