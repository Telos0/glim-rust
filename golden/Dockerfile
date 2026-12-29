# The original C++ GLIM at the versions this port was made from. It computes the reference data of the tests.
#   docker build -t glim-ref:master golden
FROM koide3/glim_ros2:humble_cuda12.2

# GPU architecture of your machine. The base image only ships sm_75+; a Pascal GPU like the MX150 needs sm_61.
ARG CUDA_ARCH=61
# Parallel compile jobs. Eigen/GTSAM-heavy files can use more than 1 GB of RAM each.
ARG JOBS=3
ARG GTSAM_POINTS=8e94654558dfbe7ddb0341de300daaf17e25ee02
ARG GLIM=1a197c999e4865f5cab7c9cd25474128413ebbca
ARG GLIM_ROS2=4d4ec524ccf1b02aa09b0af2af767ecc54343798

SHELL ["/bin/bash", "-c"]

# Keep GTSAM fixed at the version the port targets (4.3a0), update only the viewer library.
RUN apt-mark hold libgtsam-no-tbb-dev \
  && apt-get update \
  && apt-get install -y --only-upgrade libiridescence-dev libiridescence1 \
  && apt-get install -y git \
  && rm -rf /var/lib/apt/lists/*

# Remove the older sources and binaries so that nothing links against them by accident.
RUN rm -rf /root/gtsam_points /root/ros2_ws \
    /usr/local/lib/libgtsam_points* /usr/local/include/gtsam_points /usr/local/lib/cmake/gtsam_points

RUN git clone https://github.com/koide3/gtsam_points /root/gtsam_points \
  && git -C /root/gtsam_points checkout ${GTSAM_POINTS} \
  && cmake -S /root/gtsam_points -B /root/gtsam_points/build \
      -DCMAKE_BUILD_TYPE=Release -DBUILD_WITH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH} \
  && cmake --build /root/gtsam_points/build -j${JOBS} \
  && cmake --install /root/gtsam_points/build && ldconfig

RUN git clone https://github.com/koide3/glim /root/ros2_ws/src/glim \
  && git -C /root/ros2_ws/src/glim checkout ${GLIM} \
  && git clone https://github.com/koide3/glim_ros2 /root/ros2_ws/src/glim_ros2 \
  && git -C /root/ros2_ws/src/glim_ros2 checkout ${GLIM_ROS2}
WORKDIR /root/ros2_ws
RUN source /opt/ros/humble/setup.bash \
  && MAKEFLAGS=-j${JOBS} colcon build --executor sequential \
      --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_WITH_CUDA=ON -DBUILD_WITH_VIEWER=ON
