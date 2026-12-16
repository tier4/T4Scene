cmake_minimum_required(VERSION 3.17)
project(t4scene_generation LANGUAGES CXX)

find_package(ament_cmake REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(UUID REQUIRED IMPORTED_TARGET uuid)
find_package(nav_msgs REQUIRED)
find_package(autoware_vehicle_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(autoware_planning_msgs REQUIRED)
find_package(autoware_perception_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rosbag2_cpp REQUIRED)
find_package(rosbag2_compression REQUIRED)
find_package(rosbag2_storage REQUIRED)
# Let Humble initialize its XML vendor before a maps-enabled SDK finds Lanelet2.
find_package(t4scene 1.1 CONFIG REQUIRED)
find_package(t4scene_ros CONFIG REQUIRED)

add_library(t4scene_generation SHARED cpp/src/generator.cpp cpp/src/config.cpp cpp/src/bag.cpp cpp/src/observations.cpp)
set_target_properties(t4scene_generation PROPERTIES
  OUTPUT_NAME t4scene_ros2_generation
  EXPORT_NAME generation)
target_compile_features(t4scene_generation PUBLIC cxx_std_17)
target_include_directories(t4scene_generation PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(t4scene_generation PUBLIC t4scene::data
  ${nav_msgs_TARGETS} ${autoware_vehicle_msgs_TARGETS} ${geometry_msgs_TARGETS} ${autoware_planning_msgs_TARGETS} ${autoware_perception_msgs_TARGETS}
  PRIVATE t4scene::ros2::conversions PkgConfig::UUID Eigen3::Eigen rclcpp::rclcpp rosbag2_cpp::rosbag2_cpp
  rosbag2_compression::rosbag2_compression rosbag2_storage::rosbag2_storage)
if(TARGET yaml-cpp::yaml-cpp)
  target_link_libraries(t4scene_generation PRIVATE yaml-cpp::yaml-cpp)
else()
  target_link_libraries(t4scene_generation PRIVATE yaml-cpp)
endif()
install(TARGETS t4scene_generation EXPORT t4scene_generationTargets LIBRARY DESTINATION lib)
install(DIRECTORY cpp/include/ DESTINATION include)
install(DIRECTORY configs DESTINATION share/${PROJECT_NAME})

option(T4SCENE_GENERATION_PYTHON "Install the Python interface" ON)
if(T4SCENE_GENERATION_PYTHON)
  find_package(ament_cmake_python REQUIRED)
  find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
  find_package(pybind11 REQUIRED)
  ament_python_install_package(${PROJECT_NAME} PACKAGE_DIR "python/${PROJECT_NAME}")
  ament_get_python_install_dir(python_install_dir)
  pybind11_add_module(_native python/src/bindings.cpp)
  target_link_libraries(_native PRIVATE t4scene_generation t4scene::ros2::conversions
    t4scene::protobuf rclcpp::rclcpp)
  install(TARGETS _native LIBRARY DESTINATION "${python_install_dir}/${PROJECT_NAME}")
endif()

ament_export_targets(t4scene_generationTargets HAS_LIBRARY_TARGET NAMESPACE "t4scene::ros2::")
ament_export_dependencies(t4scene nav_msgs autoware_vehicle_msgs geometry_msgs autoware_planning_msgs autoware_perception_msgs)
ament_package()
