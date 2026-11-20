cmake_minimum_required(VERSION 3.17)
project(t4scene LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(T4SCENE_WITH_MAPS "Build native Lanelet2 resource codecs" OFF)
add_subdirectory(cpp)

configure_package_config_file(
  cpp/cmake/t4sceneConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/t4sceneConfig.cmake"
  INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/t4scene")
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/t4sceneConfig.cmake"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/t4scene")
install(EXPORT t4sceneTargets NAMESPACE t4scene::
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/t4scene")
install(FILES package.xml DESTINATION "${CMAKE_INSTALL_DATADIR}/t4scene")
