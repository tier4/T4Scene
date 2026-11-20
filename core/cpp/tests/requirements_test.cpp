// Exercise a consumer whose global initializer calls into another source file.
bool requires_ego();

namespace {
const bool required_before_main = requires_ego();
}

int main() { return required_before_main ? 0 : 1; }
