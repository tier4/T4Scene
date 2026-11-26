cmake_minimum_required(VERSION 3.17)
project(t4scene_ml_planner LANGUAGES CXX)

find_package(ament_cmake REQUIRED)
find_package(Boost REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(xtensor REQUIRED)
find_package(lanelet2_core REQUIRED)
find_package(t4scene CONFIG REQUIRED)

add_library(${PROJECT_NAME} SHARED
  cpp/src/preprocessing/items/ego_shape.cpp
  cpp/src/preprocessing/items/map.cpp
  cpp/src/preprocessing/items/traffic_light_features.cpp
  cpp/src/preprocessing/preprocessing_utils.cpp
  cpp/src/preprocessing/scene_input_builder.cpp
)
set_target_properties(${PROJECT_NAME} PROPERTIES EXPORT_NAME ml_planner)
target_compile_features(${PROJECT_NAME} PUBLIC cxx_std_17)
target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp/include>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}>
)
target_link_libraries(${PROJECT_NAME}
  PUBLIC Eigen3::Eigen lanelet2_core::lanelet2_core t4scene::data xtensor
  PRIVATE Boost::boost
)

install(DIRECTORY cpp/include/ DESTINATION include/${PROJECT_NAME})
install(TARGETS ${PROJECT_NAME} EXPORT ml_planner_targets LIBRARY DESTINATION lib)
ament_export_targets(ml_planner_targets HAS_LIBRARY_TARGET NAMESPACE "t4scene::")
ament_export_dependencies(Eigen3 xtensor lanelet2_core t4scene)

option(T4SCENE_ML_PLANNER_WITH_PYTHON "Install the NumPy interface" OFF)
if(T4SCENE_ML_PLANNER_WITH_PYTHON)
  if(NOT TARGET t4scene::protobuf_maps)
    message(FATAL_ERROR "The Python interface needs t4scene built with -DT4SCENE_WITH_MAPS=ON")
  endif()
  find_package(ament_cmake_python REQUIRED)
  find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
  find_package(pybind11 CONFIG REQUIRED)
  if(pybind11_VERSION VERSION_LESS "2.12")
    message(FATAL_ERROR "The Python interface needs pybind11 >= 2.12 for NumPy 2 support")
  endif()
  find_package(autoware_lanelet2_extension REQUIRED)

  # Keep the OSM regulatory-element registrars loaded when reading Python map resources.
  set(registrars ${autoware_lanelet2_extension_LIBRARIES})
  list(FILTER registrars INCLUDE REGEX "(^|[:/])(lib)?autoware_lanelet2_extension_lib(\\.|$)")
  if(NOT registrars)
    message(FATAL_ERROR "autoware_lanelet2_extension did not export its regulatory-element library")
  endif()

  pybind11_add_module(_native MODULE NO_EXTRAS cpp/src/python.cpp)
  target_link_libraries(_native PRIVATE
    ${PROJECT_NAME} t4scene::protobuf_maps
    "-Wl,--push-state,--no-as-needed" ${registrars} "-Wl,--pop-state"
  )
  ament_python_install_package(${PROJECT_NAME} PACKAGE_DIR python/${PROJECT_NAME})
  ament_get_python_install_dir(python_install_dir)
  install(TARGETS _native LIBRARY DESTINATION "${python_install_dir}/${PROJECT_NAME}")
endif()

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_t4scene_ml_planner
    cpp/tests/lane_segment_split_test.cpp
    cpp/tests/lanelet_edge_case_test.cpp
    cpp/tests/lanelet_test.cpp
    cpp/tests/map_level_selection_test.cpp
    cpp/tests/road_border_split_test.cpp
    cpp/tests/route_segment_selection_test.cpp
    cpp/tests/route_waypoints_test.cpp
    cpp/tests/scene_input_builder_test.cpp
  )
  if(TARGET test_t4scene_ml_planner)
    target_link_libraries(test_t4scene_ml_planner ${PROJECT_NAME})
  endif()
endif()

ament_package()
