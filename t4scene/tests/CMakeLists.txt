cmake_minimum_required(VERSION 3.17)
project(t4scene_protobuf_tests LANGUAGES CXX)

find_package(t4scene CONFIG REQUIRED)

add_executable(scene_exchange scene_exchange.cpp)
target_link_libraries(scene_exchange PRIVATE t4scene::protobuf)

if(TARGET t4scene::protobuf_maps)
  add_executable(map_exchange map_exchange.cpp)
  target_link_libraries(map_exchange PRIVATE t4scene::protobuf_maps)
endif()
