cmake_minimum_required(VERSION 3.0.2)
project(sss_farm_slam_demo)
find_package(catkin REQUIRED)
catkin_package()
catkin_install_python(PROGRAMS scripts/farm_sim_node.py scripts/evaluate_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
