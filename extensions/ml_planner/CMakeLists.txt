cmake_minimum_required(VERSION 3.17)
project(t4scene_ml_planner LANGUAGES CXX)

find_package(ament_cmake REQUIRED)
find_package(Boost REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(xtensor REQUIRED)
find_package(lanelet2_core REQUIRED)
find_package(t4scene CONFIG REQUIRED)

set(ml_planner_sources
  cpp/src/preprocessing/items/ego_shape.cpp
  cpp/src/preprocessing/items/map.cpp
  cpp/src/preprocessing/items/traffic_light_features.cpp
  cpp/src/preprocessing/preprocessing_utils.cpp
  cpp/src/preprocessing/scene_input_builder.cpp
)
add_library(${PROJECT_NAME} SHARED ${ml_planner_sources})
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

install(DIRECTORY cpp/include/ DESTINATION include/${PROJECT_NAME}
  PATTERN "scene_input_vjp.hpp" EXCLUDE
)
install(TARGETS ${PROJECT_NAME} EXPORT t4scene_ml_plannerTargets
  LIBRARY DESTINATION lib
)
ament_export_targets(t4scene_ml_plannerTargets HAS_LIBRARY_TARGET NAMESPACE "t4scene::")
ament_export_dependencies(Eigen3 lanelet2_core t4scene xtensor)

option(T4SCENE_ML_PLANNER_WITH_NATIVE "Build the optional Python binding and ego VJP" OFF)
if(T4SCENE_ML_PLANNER_WITH_NATIVE)
  if(NOT TARGET t4scene::protobuf_maps)
    message(FATAL_ERROR "The native binding needs t4scene built with -DT4SCENE_WITH_MAPS=ON")
  endif()
  find_package(ament_cmake_python REQUIRED)
  find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
  find_package(pybind11 CONFIG REQUIRED)
  if(pybind11_VERSION VERSION_LESS "2.12")
    message(FATAL_ERROR
      "The native ML-Planner binding requires pybind11 >= 2.12 for NumPy 2 support. "
      "Install it with the build Python, then pass -Dpybind11_DIR=<python -m pybind11 --cmakedir>.")
  endif()
  find_package(autoware_lanelet2_extension REQUIRED)
  ament_get_python_install_dir(python_install_dir)

  # Compile the same forward sources with the optional trace hooks in the
  # private module. The deployment library has neither the trace nor bindings.
  add_library(t4scene_ml_planner_python_impl STATIC ${ml_planner_sources})
  set_target_properties(t4scene_ml_planner_python_impl PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    POSITION_INDEPENDENT_CODE ON
  )
  target_compile_features(t4scene_ml_planner_python_impl PUBLIC cxx_std_17)
  target_compile_definitions(t4scene_ml_planner_python_impl PRIVATE T4SCENE_ML_PLANNER_ENABLE_VJP=1)
  target_include_directories(t4scene_ml_planner_python_impl PUBLIC cpp/include)
  target_link_libraries(t4scene_ml_planner_python_impl
    PUBLIC Eigen3::Eigen lanelet2_core::lanelet2_core t4scene::data xtensor
    PRIVATE Boost::boost
  )

  pybind11_add_module(_t4scene_ml_planner_native MODULE NO_EXTRAS cpp/src/python.cpp)
  target_compile_features(_t4scene_ml_planner_native PRIVATE cxx_std_17)
  target_link_libraries(_t4scene_ml_planner_native PRIVATE
    t4scene_ml_planner_python_impl t4scene::protobuf_maps
  )
  # A decoded map may contain Autoware regulatory elements. Keep their Lanelet2 factory
  # registrars loaded even though this binding does not reference their names directly.
  set(lanelet2_registrars ${autoware_lanelet2_extension_LIBRARIES})
  list(FILTER lanelet2_registrars INCLUDE REGEX "(^|[:/])(lib)?autoware_lanelet2_extension_lib(\\.|$)")
  if(NOT lanelet2_registrars)
    message(FATAL_ERROR "autoware_lanelet2_extension did not export its regulatory element library")
  endif()
  target_link_libraries(_t4scene_ml_planner_native PRIVATE
    "-Wl,--push-state,--no-as-needed"
    ${lanelet2_registrars}
    "-Wl,--pop-state"
  )
  install(TARGETS _t4scene_ml_planner_native LIBRARY DESTINATION "${python_install_dir}")
  ament_environment_hooks("${CMAKE_CURRENT_SOURCE_DIR}/env-hooks/native_python_path.dsv.in")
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
  if(T4SCENE_ML_PLANNER_WITH_NATIVE)
    ament_add_gtest(test_t4scene_ml_planner_map_vjp cpp/tests/map_vjp_test.cpp)
    if(TARGET test_t4scene_ml_planner_map_vjp)
      target_link_libraries(test_t4scene_ml_planner_map_vjp t4scene_ml_planner_python_impl)
    endif()
  endif()
endif()

ament_package()
