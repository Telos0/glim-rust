cmake_minimum_required(VERSION 3.22)
project(glim_rust_ros LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)  # The Rust part is 10 times slower without optimization.
endif()
set(CMAKE_CXX_STANDARD 17)
add_compile_options(-Wall -Wextra)

# The core of glim-rust. Only its C interface is used: the crate crates/ffi, which cargo builds, and its header. This
# package can be anywhere else, then the directory has to be given.
get_filename_component(PACKAGE_DIR ${CMAKE_CURRENT_SOURCE_DIR} REALPATH)
set(GLIM_RUST_DIR ${PACKAGE_DIR}/../.. CACHE PATH "Directory of glim-rust")
set(FFI ${GLIM_RUST_DIR}/crates/ffi)
if(NOT EXISTS ${FFI}/Cargo.toml)
  message(FATAL_ERROR "glim-rust is not in ${GLIM_RUST_DIR}. Give its directory with -DGLIM_RUST_DIR=...")
endif()

option(BUILD_WITH_CUDA "The modules of GLIM's GPU preset. The first build takes about 10 minutes longer" OFF)

find_package(ament_cmake REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)

# Calls cargo. Without a network: -DFETCHCONTENT_SOURCE_DIR_CORROSION=<directory with its source>
include(FetchContent)
FetchContent_Declare(
  Corrosion
  URL https://github.com/corrosion-rs/corrosion/archive/refs/tags/v0.6.1.tar.gz
  URL_HASH SHA256=e9e95b1ee2bad52681f347993fb1a5af5cce458c5ce8a2636c9e476e4babf8e3
)
FetchContent_MakeAvailable(Corrosion)

set(FEATURES "")
if(BUILD_WITH_CUDA)
  set(FEATURES FEATURES gpu)
endif()
corrosion_import_crate(MANIFEST_PATH ${FFI}/Cargo.toml CRATES glim-ffi CRATE_TYPES staticlib LOCKED ${FEATURES})

add_executable(glim_rosnode src/glim_rosnode.cpp)
target_include_directories(glim_rosnode PRIVATE ${FFI}/include)
target_link_libraries(glim_rosnode glim_ffi)
ament_target_dependencies(glim_rosnode
  diagnostic_msgs geometry_msgs nav_msgs rclcpp sensor_msgs std_msgs std_srvs tf2 tf2_ros)

install(TARGETS glim_rosnode DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch rviz DESTINATION share/${PROJECT_NAME})
ament_package()
