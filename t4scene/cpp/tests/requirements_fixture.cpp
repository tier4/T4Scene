#include <t4_scene/requirements.hpp>

bool requires_ego() {
  const t4scene::SceneRequirements requirements{{"ego"}};
  return requirements.fields().count("ego") == 1;
}
