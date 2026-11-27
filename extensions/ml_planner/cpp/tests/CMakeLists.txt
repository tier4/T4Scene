cmake_minimum_required(VERSION 3.17)
project(t4scene_ml_planner_tests LANGUAGES CXX)

enable_testing()
if(NOT TARGET t4scene::ml_planner)
  find_package(t4scene_ml_planner CONFIG REQUIRED)
endif()
find_package(GTest CONFIG REQUIRED)
add_executable(test_t4scene_ml_planner
  lane_segment_split_test.cpp
  lanelet_edge_case_test.cpp
  lanelet_test.cpp
  map_level_selection_test.cpp
  road_border_split_test.cpp
  route_segment_selection_test.cpp
  route_waypoints_test.cpp
  scene_input_builder_test.cpp
)
target_link_libraries(test_t4scene_ml_planner PRIVATE t4scene::ml_planner GTest::gtest_main)
include(GoogleTest)
gtest_discover_tests(test_t4scene_ml_planner)
