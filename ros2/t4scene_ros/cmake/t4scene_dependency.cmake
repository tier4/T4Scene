# CMake keeps imported targets even if a later search finds a different SDK.
# Once loaded, check only the installation cached in t4scene_DIR.
if(TARGET t4scene::data)
  find_package(t4scene 1.1 CONFIG REQUIRED NO_DEFAULT_PATH)
else()
  find_package(t4scene 1.1 CONFIG REQUIRED)
endif()
