#include <t4_scene/requirements.hpp>

bool requires_ego() {
  const t4::scene::SceneRequirements requirements{{"ego"}};
  return requirements.fields().count("ego") == 1;
}
