cmake_minimum_required(VERSION 3.17)
# The release version lives in package.xml, beside the other package manifests.
file(READ "${CMAKE_CURRENT_LIST_DIR}/package.xml" t4scene_manifest)
if(NOT t4scene_manifest MATCHES "<version>([0-9]+\\.[0-9]+\\.[0-9]+)</version>")
  message(FATAL_ERROR "t4scene/package.xml needs an X.Y.Z <version>")
endif()
project(t4scene VERSION "${CMAKE_MATCH_1}" LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(T4SCENE_WITH_MAPS "Build native Lanelet2 resource codecs" OFF)
add_subdirectory(cpp)

configure_package_config_file(
  cpp/cmake/t4sceneConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/t4sceneConfig.cmake"
  INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/t4scene")
# 0.x minor releases may break callers, so they are not interchangeable.
if(PROJECT_VERSION_MAJOR EQUAL 0)
  set(t4scene_compatibility SameMinorVersion)
else()
  set(t4scene_compatibility SameMajorVersion)
endif()
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/t4sceneConfigVersion.cmake"
  COMPATIBILITY ${t4scene_compatibility})
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/t4sceneConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/t4sceneConfigVersion.cmake"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/t4scene")
install(EXPORT t4sceneTargets NAMESPACE t4scene::
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/t4scene")
install(FILES package.xml DESTINATION "${CMAKE_INSTALL_DATADIR}/t4scene")
