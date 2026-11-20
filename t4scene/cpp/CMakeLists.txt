find_package(Protobuf REQUIRED)

set(t4scene_schema_dir "${CMAKE_CURRENT_SOURCE_DIR}/../proto")
set(t4scene_generated_dir "${CMAKE_CURRENT_BINARY_DIR}/generated/t4_scene/protobuf")
set(schema_file "${t4scene_schema_dir}/t4scene_exchange.proto")
set(output "${t4scene_generated_dir}/t4scene_exchange.pb")
add_custom_command(
  OUTPUT "${output}.cc" "${output}.h"
  COMMAND ${CMAKE_COMMAND} -E make_directory "${t4scene_generated_dir}"
  COMMAND protobuf::protoc --experimental_allow_proto3_optional
    "--cpp_out=${t4scene_generated_dir}" "-I${t4scene_schema_dir}" "${schema_file}"
  DEPENDS "${schema_file}"
  VERBATIM)

# Protobuf registers the exchange schema once per process. A shared library lets
# every module in a process use that single registration.
add_library(t4scene_protobuf SHARED "${output}.cc")
add_library(t4scene::protobuf ALIAS t4scene_protobuf)
set_target_properties(t4scene_protobuf PROPERTIES
  EXPORT_NAME protobuf
  VERSION ${PROJECT_VERSION}
  SOVERSION ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR})
target_compile_features(t4scene_protobuf PUBLIC cxx_std_17)
target_include_directories(t4scene_protobuf PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/generated>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(t4scene_protobuf PUBLIC protobuf::libprotobuf)
install(TARGETS t4scene_protobuf EXPORT t4sceneTargets)
install(FILES "${output}.h"
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/t4_scene/protobuf)
install(FILES "${schema_file}"
  DESTINATION ${CMAKE_INSTALL_DATADIR}/t4scene)

add_library(t4scene_data INTERFACE)
add_library(t4scene::data ALIAS t4scene_data)
set_target_properties(t4scene_data PROPERTIES EXPORT_NAME data)
target_compile_features(t4scene_data INTERFACE cxx_std_17)
target_include_directories(t4scene_data INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
install(TARGETS t4scene_data EXPORT t4sceneTargets)
target_link_libraries(t4scene_protobuf PUBLIC t4scene::data)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  PATTERN maps.hpp EXCLUDE)
if(T4SCENE_WITH_MAPS)
  install(FILES include/t4_scene/protobuf/maps.hpp
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/t4_scene/protobuf)
endif()


if(T4SCENE_WITH_MAPS)
  find_package(lanelet2_io REQUIRED)
  find_package(OpenSSL REQUIRED)
  add_library(t4scene_protobuf_maps SHARED src/maps.cpp)
  add_library(t4scene::protobuf_maps ALIAS t4scene_protobuf_maps)
  set_target_properties(t4scene_protobuf_maps PROPERTIES
    EXPORT_NAME protobuf_maps
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR})
  target_link_libraries(t4scene_protobuf_maps PUBLIC t4scene::protobuf
    lanelet2_io::lanelet2_io PRIVATE OpenSSL::Crypto)
  install(TARGETS t4scene_protobuf_maps EXPORT t4sceneTargets)
endif()
