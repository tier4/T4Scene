#pragma once

#include <stdexcept>

inline void check(bool condition, const char *why) {
  if (!condition)
    throw std::runtime_error(why);
}

template <class F> void rejects(F convert, const char *why) {
  try {
    convert();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error(why);
}
