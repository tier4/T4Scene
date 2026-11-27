cmake_minimum_required(VERSION 3.17)
project(t4scene_ml_planner LANGUAGES CXX)

include(GNUInstallDirs)

find_package(tl-expected CONFIG REQUIRED)
find_package(Boost REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(xtensor REQUIRED)
find_package(lanelet2_core REQUIRED)
find_package(t4scene CONFIG REQUIRED)

add_library(${PROJECT_NAME} SHARED
  cpp/src/map.cpp
  cpp/src/traffic_light_features.cpp
  cpp/src/tensor.cpp
  cpp/src/scene_input_builder.cpp
)
add_library(t4scene::ml_planner ALIAS ${PROJECT_NAME})
set_target_properties(${PROJECT_NAME} PROPERTIES EXPORT_NAME ml_planner)
target_compile_features(${PROJECT_NAME} PUBLIC cxx_std_17)
target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(${PROJECT_NAME}
  PUBLIC Eigen3::Eigen lanelet2_core::lanelet2_core t4scene::data tl::expected xtensor
  PRIVATE Boost::boost
)

install(DIRECTORY cpp/include/t4scene_ml_planner DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  PATTERN "detail" EXCLUDE)
install(TARGETS ${PROJECT_NAME} EXPORT ml_planner_targets)
set(config_dir "${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME}")
install(EXPORT ml_planner_targets NAMESPACE t4scene:: DESTINATION "${config_dir}")
install(FILES cmake/t4scene_ml_plannerConfig.cmake DESTINATION "${config_dir}")
install(FILES package.xml DESTINATION "${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}")

option(T4SCENE_ML_PLANNER_WITH_PYTHON "Install the NumPy interface" OFF)
if(T4SCENE_ML_PLANNER_WITH_PYTHON)
  if(NOT TARGET t4scene::protobuf_maps)
    message(FATAL_ERROR "The Python interface needs t4scene built with -DT4SCENE_WITH_MAPS=ON")
  endif()
  find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
  find_package(pybind11 CONFIG REQUIRED)
  if(pybind11_VERSION VERSION_LESS "2.12")
    message(FATAL_ERROR "The Python interface needs pybind11 >= 2.12 for NumPy 2 support")
  endif()

  # Keep the OSM regulatory-element registrars loaded when reading Python map resources.
  find_library(lanelet2_registrars NAMES autoware_lanelet2_extension_lib)
  if(NOT lanelet2_registrars)
    message(FATAL_ERROR "The Python map reader needs the autoware_lanelet2_extension library")
  endif()

  pybind11_add_module(_native MODULE NO_EXTRAS cpp/src/python.cpp)
  target_link_libraries(_native PRIVATE
    ${PROJECT_NAME} t4scene::protobuf_maps
    "-Wl,--push-state,--no-as-needed" ${lanelet2_registrars} "-Wl,--pop-state"
  )
  set(python_package_dir
    "lib/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages/${PROJECT_NAME}")
  install(FILES python/${PROJECT_NAME}/__init__.py DESTINATION "${python_package_dir}")
  install(TARGETS _native LIBRARY DESTINATION "${python_package_dir}")
endif()

option(BUILD_TESTING "Build the ML-Planner adapter tests" OFF)
if(BUILD_TESTING)
  enable_testing()
  add_subdirectory(cpp/tests)
endif()
