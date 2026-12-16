cmake_minimum_required(VERSION 3.17)
project(t4scene_ros LANGUAGES CXX)

find_package(ament_cmake REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(autoware_control_msgs REQUIRED)
find_package(autoware_planning_msgs REQUIRED)
find_package(autoware_vehicle_msgs REQUIRED)
include(cmake/t4scene_dependency.cmake)

add_library(t4scene_ros SHARED
  cpp/src/ego.cpp
  cpp/src/trajectory.cpp
  cpp/src/control.cpp
  cpp/src/time.cpp)
add_library(t4scene::ros2::conversions ALIAS t4scene_ros)
set_target_properties(t4scene_ros PROPERTIES EXPORT_NAME conversions)
target_compile_features(t4scene_ros PUBLIC cxx_std_17)
target_include_directories(t4scene_ros PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(t4scene_ros PUBLIC
  t4scene::data Eigen3::Eigen
  ${builtin_interfaces_TARGETS} ${geometry_msgs_TARGETS} ${nav_msgs_TARGETS}
  ${autoware_control_msgs_TARGETS} ${autoware_planning_msgs_TARGETS} ${autoware_vehicle_msgs_TARGETS})
install(TARGETS t4scene_ros EXPORT t4scene_rosTargets LIBRARY DESTINATION lib)
install(DIRECTORY cpp/include/ DESTINATION include)

option(T4SCENE_ROS_PYTHON "Install the Python interface" ON)
if(T4SCENE_ROS_PYTHON)
  find_package(ament_cmake_python REQUIRED)
  find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
  find_package(pybind11 REQUIRED)
  find_package(rclcpp REQUIRED)
  ament_python_install_package(${PROJECT_NAME})
  ament_get_python_install_dir(python_install_dir)
  pybind11_add_module(_native python/src/bindings.cpp)
  target_link_libraries(_native PRIVATE t4scene_ros t4scene::protobuf rclcpp::rclcpp)
  install(TARGETS _native LIBRARY DESTINATION "${python_install_dir}/${PROJECT_NAME}")
endif()

if(BUILD_TESTING)
  add_subdirectory(cpp/tests)
  if(T4SCENE_ROS_PYTHON)
    find_package(ament_cmake_pytest REQUIRED)
    set(T4SCENE_ROS_TEST_PYTHON "${Python3_EXECUTABLE}" CACHE FILEPATH
      "Python interpreter with pytest and the matching t4scene wheel")
    ament_add_pytest_test(test_messages test
      PYTHON_EXECUTABLE "${T4SCENE_ROS_TEST_PYTHON}"
      ENV "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1")
  endif()
endif()

ament_export_targets(t4scene_rosTargets HAS_LIBRARY_TARGET NAMESPACE "t4scene::ros2::")
ament_export_dependencies(t4scene Eigen3 builtin_interfaces geometry_msgs nav_msgs
  autoware_control_msgs autoware_planning_msgs autoware_vehicle_msgs)
ament_package(CONFIG_EXTRAS "cmake/t4scene_dependency.cmake")
