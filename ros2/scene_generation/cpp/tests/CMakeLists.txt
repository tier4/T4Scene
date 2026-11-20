cmake_minimum_required(VERSION 3.17)
project(t4scene_generation_consumer LANGUAGES CXX)

find_package(t4scene_scene_generation CONFIG REQUIRED)
find_package(rosbag2_cpp REQUIRED)
find_package(rclcpp REQUIRED)

enable_testing()
add_executable(generator_test generator_test.cpp)
target_link_libraries(generator_test PRIVATE
  t4scene_scene_generation::scene_generation t4scene::protobuf
  rosbag2_cpp::rosbag2_cpp rclcpp::rclcpp)
add_test(NAME generation COMMAND generator_test
  "${t4scene_scene_generation_DIR}/../configs" "${CMAKE_CURRENT_BINARY_DIR}")
