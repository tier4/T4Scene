find_package(Protobuf REQUIRED)

set(t4scene_schema_dir "${CMAKE_CURRENT_SOURCE_DIR}/../proto")
set(t4scene_generated_dir "${CMAKE_CURRENT_BINARY_DIR}/generated/t4_scene/protobuf")
set(t4scene_schemas common objects annotations perception_output planning_output scene_output t4_scene)
set(schema_files)
set(generated_sources)
set(generated_headers)
foreach(schema IN LISTS t4scene_schemas)
  list(APPEND schema_files "${t4scene_schema_dir}/${schema}.proto")
  list(APPEND generated_sources "${t4scene_generated_dir}/${schema}.pb.cc")
  list(APPEND generated_headers "${t4scene_generated_dir}/${schema}.pb.h")
endforeach()
# protoc includes an imported schema by its import path ("common.pb.h"); name the
# installed location instead.
add_custom_command(
  OUTPUT ${generated_sources} ${generated_headers}
  COMMAND ${CMAKE_COMMAND} -E make_directory "${t4scene_generated_dir}"
  COMMAND protobuf::protoc --experimental_allow_proto3_optional
    "--cpp_out=${t4scene_generated_dir}" "-I${t4scene_schema_dir}" ${schema_files}
  COMMAND ${CMAKE_COMMAND} "-DDIR=${t4scene_generated_dir}" "-DSCHEMAS=${t4scene_schemas}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/qualify_includes.cmake"
  DEPENDS ${schema_files} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/qualify_includes.cmake"
  VERBATIM)

# Protobuf registers the exchange schema once per process. A shared library lets
# every module in a process use that single registration.
add_library(t4scene_protobuf SHARED ${generated_sources})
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
install(FILES ${generated_headers}
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/t4_scene/protobuf)
install(FILES ${schema_files}
  DESTINATION ${CMAKE_INSTALL_DATADIR}/t4scene)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(taxonomy_dir "${CMAKE_CURRENT_SOURCE_DIR}/../taxonomy")
set(taxonomy_header "${CMAKE_CURRENT_BINARY_DIR}/generated/t4_scene/perception_labels_v1.hpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${taxonomy_dir}/generate.py" "${taxonomy_dir}/perception-labels-v1.yaml")
execute_process(COMMAND "${Python3_EXECUTABLE}" "${taxonomy_dir}/generate.py"
  "${taxonomy_dir}/perception-labels-v1.yaml" "${taxonomy_header}" RESULT_VARIABLE taxonomy_status)
if(NOT taxonomy_status EQUAL 0)
  message(FATAL_ERROR "Could not generate perception label definitions")
endif()
install(FILES "${taxonomy_header}" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/t4_scene)
install(FILES "${taxonomy_dir}/perception-labels-v1.yaml" DESTINATION ${CMAKE_INSTALL_DATADIR}/t4scene/taxonomy)

add_library(t4scene_data INTERFACE)
add_library(t4scene::data ALIAS t4scene_data)
set_target_properties(t4scene_data PROPERTIES EXPORT_NAME data)
target_compile_features(t4scene_data INTERFACE cxx_std_17)
target_include_directories(t4scene_data INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/generated>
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
