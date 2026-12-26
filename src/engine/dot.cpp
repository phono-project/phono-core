#include "engine/dot.hpp"

#include <cpuinfo.h>
#if CPUINFO_ARCH_ARM64
#if defined(_MSC_VER) && !defined(__clang__)
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif
#elif CPUINFO_ARCH_X86_64
#include <immintrin.h>
#endif

namespace phono::engine {
namespace {
using Kernel = int64_t (*)(const int8_t*, const int8_t*, int);

int64_t scalar(const int8_t* a, const int8_t* w, int width) {
    int64_t sum = 0;
    for (int i = 0; i < width; ++i)
        sum += int(a[i]) * w[i];
    return sum;
}

#if CPUINFO_ARCH_ARM64
int64_t neon(const int8_t* a, const int8_t* w, int width) {
    int32x4_t sum = vdupq_n_s32(0);
    for (int i = 0; i < width; i += 16) {
        auto x = vld1q_s8(a + i), y = vld1q_s8(w + i);
        sum = vpadalq_s16(sum, vmull_s8(vget_low_s8(x), vget_low_s8(y)));
        sum = vpadalq_s16(sum, vmull_high_s8(x, y));
    }
    return vaddvq_s32(sum);
}

#if defined(__clang__)
__attribute__((target("dotprod")))
#elif defined(__GNUC__)
__attribute__((target("+dotprod")))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
int64_t dotprod(const int8_t* a, const int8_t* w, int width) {
    int32x4_t sum = vdupq_n_s32(0);
    for (int i = 0; i < width; i += 16)
        sum = vdotq_s32(sum, vld1q_s8(a + i), vld1q_s8(w + i));
    return vaddvq_s32(sum);
}
#elif CPUINFO_ARCH_X86_64
// Sign-extend both operands. maddubs saturates its adjacent pair sums.
#if defined(_MSC_VER) && !defined(__clang__)
__declspec(noinline)
#else
__attribute__((target("avx2")))
#endif
int64_t dot_avx2(const int8_t* a, const int8_t* w, int width) {
    auto sum = _mm256_setzero_si256();
    for (int i = 0; i < width; i += 16) {
        auto x = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
        auto y = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i)));
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(x, y));
    }
    auto v = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    v = _mm_hadd_epi32(v, v);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(v, v));
}
#endif

// Reuse XNNPACK's CPU detection. Keep optional instructions out of the
// baseline path and resolve the kernel once, outside the model lifecycle.
Kernel select_kernel() {
#if CPUINFO_ARCH_ARM64
    return cpuinfo_initialize() && cpuinfo_has_arm_neon_dot() ? dotprod : neon;
#elif CPUINFO_ARCH_X86_64
    return cpuinfo_initialize() && cpuinfo_has_x86_avx2() ? dot_avx2 : scalar;
#else
    return scalar;
#endif
}
} // namespace

int64_t dot_i8(const int8_t* a, const int8_t* w, int width) {
    if (width % 16 || width > INT32_MAX / (128 * 128))
        return scalar(a, w, width);
    static const Kernel kernel = select_kernel();
    return kernel(a, w, width);
}
} // namespace phono::engine
