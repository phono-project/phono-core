#pragma once

#include <stdint.h>

namespace phono::engine {
// Exact signed dot product for one sparse projection row.
int64_t dot_i8(const int8_t* a, const int8_t* w, int width);
} // namespace phono::engine
