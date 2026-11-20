cmake_minimum_required(VERSION 3.17)
project(t4scene_contract_tests LANGUAGES CXX)

option(T4SCENE_TEST_XTENSOR "Check the optional xtensor adapter" OFF)
if(T4SCENE_TEST_XTENSOR)
  # Humble's Lanelet2 adds a legacy FindTBB that shadows oneTBB's config.
  find_package(xtensor CONFIG REQUIRED)
endif()
find_package(t4scene CONFIG REQUIRED)
enable_testing()

# Compile the editable records without linking the Protobuf runtime.
add_executable(records_test records_test.cpp)
target_link_libraries(records_test PRIVATE t4scene::data)
add_test(NAME records COMMAND records_test)

add_executable(requirements_test requirements_test.cpp requirements_fixture.cpp)
target_link_libraries(requirements_test PRIVATE t4scene::data)
add_test(NAME requirements COMMAND requirements_test)

add_executable(protobuf_test protobuf_test.cpp)
target_link_libraries(protobuf_test PRIVATE t4scene::protobuf)
add_test(NAME protobuf COMMAND protobuf_test)

if(T4SCENE_TEST_XTENSOR)
  add_executable(xtensor_test xtensor_test.cpp)
  target_link_libraries(xtensor_test PRIVATE t4scene::data xtensor)
  add_test(NAME xtensor COMMAND xtensor_test)
endif()

if(TARGET t4scene::protobuf_maps)
  add_executable(native_map_test native_map_test.cpp)
  target_link_libraries(native_map_test PRIVATE t4scene::protobuf_maps)
  add_test(NAME native_map COMMAND native_map_test)
endif()
