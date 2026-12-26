#pragma once
#include <vector>
#include <cmath>
namespace phono::engine {
class Rotary {
    int head;
    std::vector<float> table;

  public:
    Rotary(int rows, int dim, float base) : head(dim), table(size_t(rows) * dim) {
        for (int j = 0; j < dim / 2; ++j) {
            float rate = std::pow(base, -2.f * j / dim);
            for (int i = 0; i < rows; ++i) {
                table[i * dim + j] = std::cos(i * rate);
                table[i * dim + j + dim / 2] = std::sin(i * rate);
            }
        }
    }
    std::vector<float> slice(int start, int count) const {
        auto begin = table.begin() + start * head;
        return {begin, begin + count * head};
    }
    void apply(float* k, int position, int width) const {
        const float* pos = table.data() + position * head;
        int half = head / 2;
        for (int j = 0; j < width; j += head)
            for (int a = 0; a < half; a++) {
                float u = k[j + a], v = k[j + a + half];
                k[j + a] = u * pos[a] - v * pos[a + half];
                k[j + a + half] = v * pos[a] + u * pos[a + half];
            }
    }
};
} // namespace phono::engine
