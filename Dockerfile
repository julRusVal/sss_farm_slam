# sam_slam (SSS Farm SLAM, IROS 2025) - ROS 1 Noetic + GTSAM online side-scan sonar SLAM, headless demo.
#
# Build:   docker build -t sss_farm_slam .
#
# Run the demo (CPU only, ~15 min): the online SLAM node of launch/experiments/iros_method_{1,2,3}.launch
# is fed by a synthetic algae-farm side-scan survey (the real survey on Zenodo 17246234 is access-
# restricted). Prints DR / online / final position RMSE vs ground truth and "[demo] RESULT: PASS|FAIL".
#          docker run --rm sss_farm_slam
#          docker run --rm sss_farm_slam /catkin_ws/src/sam_slam/docker/run_demo.bash 2       # one method
#
# Keep the outputs (trajectory CSVs, fig-final.png, fig-online.png, fig-position-error.png):
#          mkdir -p out && docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e SSS_DEMO_OUTPUT=/out \
#              -v "$PWD/out:/out" sss_farm_slam
#
# With the authors' rosbag (if you have access), RViz needs X11 and the SMaRC packages
# (sss_object_detection, sam_dead_reckoning) that are not included here:
#          docker run --rm -it -v /path/to/bags:/bags sss_farm_slam bash

FROM ros:noetic-ros-base-focal

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    PYTHONUNBUFFERED=1 \
    MAKEFLAGS=-j3

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-pip python3-numpy python3-scipy python3-matplotlib python3-networkx python3-opencv \
        ros-noetic-tf ros-noetic-tf2-ros ros-noetic-tf2-geometry-msgs ros-noetic-vision-msgs \
        ros-noetic-visualization-msgs ros-noetic-nav-msgs ros-noetic-message-generation \
        ros-noetic-message-runtime bsdmainutils \
    && rm -rf /var/lib/apt/lists/*

# GTSAM Python wrapper (wheel for Python 3.8)
RUN pip3 install "gtsam==4.2"

COPY . /catkin_ws/src/sam_slam
# The SMaRC sss_object_detection package only provides the ObjectID enum to sam_slam
ENV PYTHONPATH=/catkin_ws/src/sam_slam/docker/stubs/python

# catkin does not look for packages nested inside a package, so link the helper packages next to it
RUN ln -s /catkin_ws/src/sam_slam/docker/stubs/smarc_msgs /catkin_ws/src/smarc_msgs \
    && ln -s /catkin_ws/src/sam_slam/docker/sss_farm_slam_demo /catkin_ws/src/sss_farm_slam_demo \
    && . /opt/ros/noetic/setup.sh \
    && cd /catkin_ws && catkin_make -j3 \
    && useradd -m -u 1000 slam

USER slam
WORKDIR /home/slam
CMD ["/catkin_ws/src/sam_slam/docker/run_demo.bash"]
