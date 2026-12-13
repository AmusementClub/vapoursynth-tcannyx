// GPL-3.0-or-later; adapted from HomeOfVapourSynthEvolution/VapourSynth-TCanny.
//
// CPU SIMD path: one Highway source compiled for every target (SSE2, AVX2 and AVX-512 on x86, NEON and SVE2_128 on AArch64).
// It is a port, operation for operation, of upstream r14's VCL kernels (its TCanny_SSE2/AVX2/AVX512.cpp), so x86 output stays
// bit-identical to upstream at opt 2/3/4: keep the expression trees (and MulAdd/MulSub where VCL had mul_add/mul_sub)
// exactly as they are. Dispatch is per instance through tcannySelectSimd, not Highway's process-wide chosen target,
// because `opt` is a filter argument.

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "cpu_simd.cpp"
#include "cpu_simd_targets.h"
#include <hwy/foreach_target.h>  // re-includes this file once per target
#include <hwy/highway.h>

#include <stdexcept>

#include "cpu_direction-inl.h"  // DF/DI/VF, k, ifAdd, atan2Vcl, directionBin

#include "cpu_reference.h"

HWY_BEFORE_NAMESPACE();
namespace tcanny_simd {
namespace HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

template<typename pixel_t>
HWY_INLINE VF loadPixels(const pixel_t* p) {
    const DF df;
    if constexpr (std::is_same_v<pixel_t, float>) {
        return hn::LoadU(df, p);
    } else {
        const hn::Rebind<pixel_t, DF> dp;
        return hn::ConvertTo(df, hn::PromoteTo(DI(), hn::LoadU(dp, p)));
    }
}

// On Linux AArch64 eight independent chains shorten the critical path
// for both integer and float blur. Keep the Apple Silicon policy separate.
#if defined(__linux__) && (HWY_TARGET == HWY_SVE2_128 || HWY_TARGET == HWY_NEON || HWY_TARGET == HWY_NEON_WITHOUT_AES)
constexpr bool kArmUnroll = true;
#else
constexpr bool kArmUnroll = false;
#endif

// Four-way unrolling and immediate row consumption make the two-pass integer ring
// worthwhile on AVX-512 (Emerald Rapids and Cascade Lake). The vertical-only
// kernel is not unrolled and regressed at small radii. Keep its previous policy.
template<typename pixel_t, bool horizontal>
constexpr bool kBlurRing = !std::is_same_v<pixel_t, float> &&
#ifdef TCANNY_BLUR_RING
    TCANNY_BLUR_RING;
#else
    (HWY_TARGET == HWY_SSE2 || HWY_TARGET == HWY_AVX2 || (horizontal && (HWY_TARGET == HWY_AVX3 || kArmUnroll)));
#endif

// Upstream's vertical blur window: the source row of every tap for the current output row, reflected at the top and the
// bottom (upstream walks row pointers; these are the same rows as indices). Integer rows are converted to float once,
// into a ring keyed by row index, instead of once per tap: a window never holds more than `diameter` distinct rows,
// all within a contiguous range of that length, so slots do not collide. The conversion is exact, so every sum is
// unchanged. Used only when kBlurRing; otherwise the blurs walk row pointers exactly as upstream.
template<typename pixel_t>
class VerticalWindow {
public:
    VerticalWindow(const pixel_t* src, ptrdiff_t srcStride, int width, int height, int radius, float* ring, size_t ringPitch)
        : src_{ src }, srcStride_{ srcStride }, width_{ width }, height_{ height }, radius_{ radius }, diameter_{ radius * 2 + 1 },
          rows_{ std::make_unique<int[]>(diameter_) }, held_{ std::make_unique<int[]>(diameter_) },
          taps_{ std::make_unique<const float*[]>(diameter_) }, ring_{ ring }, ringPitch_{ ringPitch } {
        rows_[radius] = 0;
        for (auto i{ 1 }; i <= radius; i++)
            rows_[radius - i] = rows_[radius + i] = i;
        std::fill_n(held_.get(), diameter_, -1);
    }

    // Rows of the taps for the current output row (converting the ones not in the ring yet).
    const float* const* taps() noexcept {
        for (auto v{ 0 }; v < diameter_; v++) {
            const auto r{ rows_[v] };
            const auto slot{ r % diameter_ };
            float* row{ ring_ + ringPitch_ * slot };
            if (held_[slot] != r) {
                const DF df;
                const pixel_t* s{ src_ + srcStride_ * r };
                for (auto x{ 0 }; x < width_; x += static_cast<int>(hn::Lanes(df)))
                    hn::Store(loadPixels(s + x), df, row + x);
                held_[slot] = r;
            }
            taps_[v] = row;
        }
        return taps_.get();
    }

    void advance(int y) noexcept {  // after output row y, as upstream's pointer walk
        for (auto i{ 0 }; i < diameter_ - 1; i++)
            rows_[i] = rows_[i + 1];
        rows_[diameter_ - 1] += (y < height_ - 1 - radius_) ? 1 : -1;
    }

private:
    const pixel_t* src_;
    ptrdiff_t srcStride_;
    int width_, height_, radius_, diameter_;
    std::unique_ptr<int[]> rows_, held_;
    std::unique_ptr<const float*[]> taps_;
    float* ring_;
    size_t ringPitch_;
};

// Float input is already in the tap format. Point straight into the source
// and share the four-way kernel without allocating or touching a conversion ring.
template <>
class VerticalWindow<float> {
public:
    VerticalWindow(const float* src, ptrdiff_t stride, int, int height, int radius, float*, size_t)
        : stride_{ stride }, height_{ height }, radius_{ radius }, taps_{ std::make_unique<const float*[]>(2 * radius + 1) } {
        taps_[radius] = src;
        for (int i = 1; i <= radius; ++i)
            taps_[radius - i] = taps_[radius + i] = src + stride * i;
    }

    const float* const* taps() const noexcept { return taps_.get(); }

    void advance(int y) noexcept {
        // With radius == height - 1 the final tap is already on the first row.
        if (y == height_ - 1) return;
        for (int i = 0; i < 2 * radius_; ++i)
            taps_[i] = taps_[i + 1];
        taps_[2 * radius_] += (y < height_ - 1 - radius_) ? stride_ : -stride_;
    }

private:
    ptrdiff_t stride_;
    int height_, radius_;
    std::unique_ptr<const float*[]> taps_;
};

// Blur and gradient rows are now consumed immediately in every SIMD mode.
template<typename pixel_t, class Output>
static void gaussianBlur(const pixel_t* __srcp, float* temp, Output& out, const int width, const int height,
                         const ptrdiff_t srcStride, const int radiusH, const int radiusV,
                         const float* weightsH, const float* weightsV) noexcept {
    const DF df;
    const int step{ static_cast<int>(hn::Lanes(df)) };
    auto diameter{ radiusV * 2 + 1 };
    auto _srcp{ std::make_unique<const pixel_t* []>(diameter) };

    _srcp[radiusV] = __srcp;
    for (auto i{ 1 }; i <= radiusV; i++)
        _srcp[radiusV - i] = _srcp[radiusV + i] = _srcp[radiusV] + srcStride * i;

    weightsH += radiusH;

    for (auto y{ 0 }; y < height; y++) {
        float* dstp = out.row(y);
        for (auto x{ 0 }; x < width; x += step) {
            auto sum{ hn::Zero(df) };

            for (auto v{ 0 }; v < diameter; v++)
                sum = hn::MulAdd(loadPixels(_srcp[v] + x), hn::Set(df, weightsV[v]), sum);

            hn::Store(sum, df, temp + x);
        }

        for (auto i{ 1 }; i <= radiusH; i++) {
            temp[-i] = temp[i];
            temp[width - 1 + i] = temp[width - 1 - i];
        }

        for (auto x{ 0 }; x < width; x += step) {
            auto sum{ hn::Zero(df) };

            for (auto v{ -radiusH }; v <= radiusH; v++)
                sum = hn::MulAdd(hn::LoadU(df, temp + x + v), hn::Set(df, weightsH[v]), sum);

            hn::Store(sum, df, dstp + x);
        }

        for (auto i{ 0 }; i < diameter - 1; i++)
            _srcp[i] = _srcp[i + 1];
        _srcp[diameter - 1] += (y < height - 1 - radiusV) ? srcStride : -srcStride;
        out.complete(y);
    }
}

// Two-pass blur with independent FMA chains. Only integer inputs use a conversion ring.
template<typename pixel_t, class Output>
static void gaussianBlurUnrolled(const pixel_t* srcp, float* temp, Output& out, const int width, const int height,
                                 const ptrdiff_t srcStride, const int radiusH, const int radiusV,
                                 const float* weightsH, const float* weightsV, float* ring, const size_t ringPitch) noexcept {
    const DF df;
    const int step{ static_cast<int>(hn::Lanes(df)) };
    const auto diameter{ radiusV * 2 + 1 };
    VerticalWindow<pixel_t> window{ srcp, srcStride, width, height, radiusV, ring, ringPitch };
    weightsH += radiusH;

    for (auto y{ 0 }; y < height; y++) {
        float* dstp = out.row(y);
        const float* const* taps{ window.taps() };
        // The 128-bit Arm paths have enough registers for eight independent
        // sums. Keep the original tap order within every output pixel.
        constexpr int vectors = kArmUnroll ? 8 : 4;
        int x{ 0 };
        for (; x <= width - vectors * step; x += vectors * step) {
            auto s0 = hn::Zero(df), s1 = s0, s2 = s0, s3 = s0;
            [[maybe_unused]] auto s4 = s0, s5 = s0, s6 = s0, s7 = s0;
            for (auto v{ 0 }; v < diameter; v++) {
                const auto weight = hn::Set(df, weightsV[v]);
                const float *row = taps[v] + x;
                s0 = hn::MulAdd(hn::LoadU(df, row), weight, s0);
                s1 = hn::MulAdd(hn::LoadU(df, row + step), weight, s1);
                s2 = hn::MulAdd(hn::LoadU(df, row + 2 * step), weight, s2);
                s3 = hn::MulAdd(hn::LoadU(df, row + 3 * step), weight, s3);
                if constexpr (kArmUnroll) {
                    s4 = hn::MulAdd(hn::LoadU(df, row + 4 * step), weight, s4);
                    s5 = hn::MulAdd(hn::LoadU(df, row + 5 * step), weight, s5);
                    s6 = hn::MulAdd(hn::LoadU(df, row + 6 * step), weight, s6);
                    s7 = hn::MulAdd(hn::LoadU(df, row + 7 * step), weight, s7);
                }
            }
            hn::Store(s0, df, temp + x);
            hn::Store(s1, df, temp + x + step);
            hn::Store(s2, df, temp + x + 2 * step);
            hn::Store(s3, df, temp + x + 3 * step);
            if constexpr (kArmUnroll) {
                hn::Store(s4, df, temp + x + 4 * step);
                hn::Store(s5, df, temp + x + 5 * step);
                hn::Store(s6, df, temp + x + 6 * step);
                hn::Store(s7, df, temp + x + 7 * step);
            }
        }
        for (; x < width; x += step) {
            auto sum{ hn::Zero(df) };

            for (auto v{ 0 }; v < diameter; v++)
                sum = hn::MulAdd(hn::LoadU(df, taps[v] + x), hn::Set(df, weightsV[v]), sum);

            hn::Store(sum, df, temp + x);
        }

        for (auto i{ 1 }; i <= radiusH; i++) {
            temp[-i] = temp[i];
            temp[width - 1 + i] = temp[width - 1 - i];
        }

        x = 0;
        for (; x <= width - vectors * step; x += vectors * step) {
            auto s0 = hn::Zero(df), s1 = s0, s2 = s0, s3 = s0;
            [[maybe_unused]] auto s4 = s0, s5 = s0, s6 = s0, s7 = s0;
            for (auto v{ -radiusH }; v <= radiusH; v++) {
                const auto weight = hn::Set(df, weightsH[v]);
                const float *row = temp + v + x;
                s0 = hn::MulAdd(hn::LoadU(df, row), weight, s0);
                s1 = hn::MulAdd(hn::LoadU(df, row + step), weight, s1);
                s2 = hn::MulAdd(hn::LoadU(df, row + 2 * step), weight, s2);
                s3 = hn::MulAdd(hn::LoadU(df, row + 3 * step), weight, s3);
                if constexpr (kArmUnroll) {
                    s4 = hn::MulAdd(hn::LoadU(df, row + 4 * step), weight, s4);
                    s5 = hn::MulAdd(hn::LoadU(df, row + 5 * step), weight, s5);
                    s6 = hn::MulAdd(hn::LoadU(df, row + 6 * step), weight, s6);
                    s7 = hn::MulAdd(hn::LoadU(df, row + 7 * step), weight, s7);
                }
            }
            hn::Store(s0, df, dstp + x);
            hn::Store(s1, df, dstp + x + step);
            hn::Store(s2, df, dstp + x + 2 * step);
            hn::Store(s3, df, dstp + x + 3 * step);
            if constexpr (kArmUnroll) {
                hn::Store(s4, df, dstp + x + 4 * step);
                hn::Store(s5, df, dstp + x + 5 * step);
                hn::Store(s6, df, dstp + x + 6 * step);
                hn::Store(s7, df, dstp + x + 7 * step);
            }
        }
        for (; x < width; x += step) {
            auto sum{ hn::Zero(df) };

            for (auto v{ -radiusH }; v <= radiusH; v++)
                sum = hn::MulAdd(hn::LoadU(df, temp + x + v), hn::Set(df, weightsH[v]), sum);

            hn::Store(sum, df, dstp + x);
        }

        window.advance(y);
        out.complete(y);
    }
}

// Vertical-only blur of an integer plane through the converted-row ring (kBlurRing); same sums as gaussianBlurV.
template<typename pixel_t, class Output>
static void gaussianBlurVRing(const pixel_t* srcp, Output& out, const int width, const int height, const ptrdiff_t srcStride,
                              const int radius, const float* weights, float* ring, const size_t ringPitch) noexcept {
    const DF df;
    const int step{ static_cast<int>(hn::Lanes(df)) };
    const auto diameter{ radius * 2 + 1 };
    VerticalWindow<pixel_t> window{ srcp, srcStride, width, height, radius, ring, ringPitch };

    for (auto y{ 0 }; y < height; y++) {
        float* dstp = out.row(y);
        const float* const* taps{ window.taps() };
        for (auto x{ 0 }; x < width; x += step) {
            auto sum{ hn::Zero(df) };

            for (auto v{ 0 }; v < diameter; v++)
                sum = hn::MulAdd(hn::LoadU(df, taps[v] + x), hn::Set(df, weights[v]), sum);

            hn::Store(sum, df, dstp + x);
        }
        window.advance(y);
        out.complete(y);
    }
}

template<typename pixel_t, class Output>
static void gaussianBlurH(const pixel_t* _srcp, float* temp, Output& out, const int width, const int height,
                          const ptrdiff_t srcStride, const int radius, const float* weights) noexcept {
    const DF df;
    const int step{ static_cast<int>(hn::Lanes(df)) };
    weights += radius;

    for (auto y{ 0 }; y < height; y++) {
        float* dstp = out.row(y);
        for (auto x{ 0 }; x < width; x += step)
            hn::Store(loadPixels(_srcp + x), df, temp + x);

        for (auto i{ 1 }; i <= radius; i++) {
            temp[-i] = temp[i];
            temp[width - 1 + i] = temp[width - 1 - i];
        }

        for (auto x{ 0 }; x < width; x += step) {
            auto sum{ hn::Zero(df) };

            for (auto v{ -radius }; v <= radius; v++)
                sum = hn::MulAdd(hn::LoadU(df, temp + x + v), hn::Set(df, weights[v]), sum);

            hn::Store(sum, df, dstp + x);
        }

        _srcp += srcStride;
        out.complete(y);
    }
}

template<typename pixel_t, class Output>
static void gaussianBlurV(const pixel_t* __srcp, Output& out, const int width, const int height, const ptrdiff_t srcStride,
                          const int radius, const float* weights) noexcept {
    const DF df;
    const int step{ static_cast<int>(hn::Lanes(df)) };
    auto diameter{ radius * 2 + 1 };
    auto _srcp{ std::make_unique<const pixel_t* []>(diameter) };

    _srcp[radius] = __srcp;
    for (auto i{ 1 }; i <= radius; i++)
        _srcp[radius - i] = _srcp[radius + i] = _srcp[radius] + srcStride * i;

    for (auto y{ 0 }; y < height; y++) {
        float* dstp = out.row(y);
        for (auto x{ 0 }; x < width; x += step) {
            auto sum{ hn::Zero(df) };

            for (auto v{ 0 }; v < diameter; v++)
                sum = hn::MulAdd(loadPixels(_srcp[v] + x), hn::Set(df, weights[v]), sum);

            hn::Store(sum, df, dstp + x);
        }

        for (auto i{ 0 }; i < diameter - 1; i++)
            _srcp[i] = _srcp[i + 1];
        _srcp[diameter - 1] += (y < height - 1 - radius) ? srcStride : -srcStride;
        out.complete(y);
    }
}

template<typename pixel_t, class Output>
static void copyPlane(const pixel_t* srcp, Output& out, const int width, const int height, const ptrdiff_t srcStride) noexcept {
    const DF df;
    const int step{ static_cast<int>(hn::Lanes(df)) };

    for (auto y{ 0 }; y < height; y++) {
        float* dstp = out.row(y);
        for (auto x{ 0 }; x < width; x += step)
            hn::Store(loadPixels(srcp + x), df, dstp + x);

        srcp += srcStride;
        out.complete(y);
    }
}

// GCC 13 has no arithmetic operators for sizeless SVE vectors. Fold the
// Highway operations left to right to preserve each upstream rounding step.
template<class... Rest>
HWY_INLINE VF addChain(VF v, Rest... terms) {
    ((v = hn::Add(v, terms)), ...);
    return v;
}

template<class... Rest>
HWY_INLINE VF subChain(VF v, Rest... terms) {
    ((v = hn::Sub(v, terms)), ...);
    return v;
}

// One row of upstream's detectEdge: gradient magnitude, and the direction bin when `direction` is not null (mode 0).
HWY_INLINE void edgeRow(const float* prev2, const float* prev, const float* cur, const float* next, const float* next2,
                        float* gradient, int* direction, const int width, const int op, const float scale) {
    const DF df;
    const DI di;
    const int step{ static_cast<int>(hn::Lanes(df)) };
    for (auto x{ 0 }; x < width; x += step) {
        VF gx{ hn::Zero(df) }, gy{ hn::Zero(df) };

        if (op != FDOG) {
            auto c1{ hn::LoadU(df, prev + x - 1) };
            auto c2{ hn::LoadU(df, prev + x) };
            auto c3{ hn::LoadU(df, prev + x + 1) };
            auto c4{ hn::LoadU(df, cur + x - 1) };
            auto c6{ hn::LoadU(df, cur + x + 1) };
            auto c7{ hn::LoadU(df, next + x - 1) };
            auto c8{ hn::LoadU(df, next + x) };
            auto c9{ hn::LoadU(df, next + x + 1) };

            switch (op) {
            case TRITICAL:
                gx = hn::Sub(c6, c4);
                gy = hn::Sub(c2, c8);
                break;
            case PREWITT:
                gx = hn::Mul(subChain(addChain(c3, c6, c9), c1, c4, c7), k(0.5f));
                gy = hn::Mul(subChain(addChain(c1, c2, c3), c7, c8, c9), k(0.5f));
                break;
            case SOBEL:
                gx = subChain(hn::Add(c3, hn::MulAdd(k(2.0f), c6, c9)), c1, hn::MulAdd(k(2.0f), c4, c7));
                gy = subChain(hn::Add(c1, hn::MulAdd(k(2.0f), c2, c3)), c7, hn::MulAdd(k(2.0f), c8, c9));
                break;
            case SCHARR:
                gx = hn::Sub(hn::MulAdd(k(3.0f), hn::Add(c3, c9), hn::Mul(k(10.0f), c6)),
                             hn::MulAdd(k(3.0f), hn::Add(c1, c7), hn::Mul(k(10.0f), c4)));
                gy = hn::Sub(hn::MulAdd(k(3.0f), hn::Add(c1, c3), hn::Mul(k(10.0f), c2)),
                             hn::MulAdd(k(3.0f), hn::Add(c7, c9), hn::Mul(k(10.0f), c8)));
                break;
            case KROON:
                gx = hn::Sub(hn::MulAdd(k(17.0f), hn::Add(c3, c9), hn::Mul(k(61.0f), c6)),
                             hn::MulAdd(k(17.0f), hn::Add(c1, c7), hn::Mul(k(61.0f), c4)));
                gy = hn::Sub(hn::MulAdd(k(17.0f), hn::Add(c1, c3), hn::Mul(k(61.0f), c2)),
                             hn::MulAdd(k(17.0f), hn::Add(c7, c9), hn::Mul(k(61.0f), c8)));
                break;
            case KIRSCH:
                auto g1{ hn::MulSub(k(5.0f), addChain(c1, c2, c3), hn::Mul(k(3.0f), addChain(c4, c6, c7, c8, c9))) };
                auto g2{ hn::MulSub(k(5.0f), addChain(c1, c2, c4), hn::Mul(k(3.0f), addChain(c3, c6, c7, c8, c9))) };
                auto g3{ hn::MulSub(k(5.0f), addChain(c1, c4, c7), hn::Mul(k(3.0f), addChain(c2, c3, c6, c8, c9))) };
                auto g4{ hn::MulSub(k(5.0f), addChain(c4, c7, c8), hn::Mul(k(3.0f), addChain(c1, c2, c3, c6, c9))) };
                auto g5{ hn::MulSub(k(5.0f), addChain(c7, c8, c9), hn::Mul(k(3.0f), addChain(c1, c2, c3, c4, c6))) };
                auto g6{ hn::MulSub(k(5.0f), addChain(c6, c8, c9), hn::Mul(k(3.0f), addChain(c1, c2, c3, c4, c7))) };
                auto g7{ hn::MulSub(k(5.0f), addChain(c3, c6, c9), hn::Mul(k(3.0f), addChain(c1, c2, c4, c7, c8))) };
                auto g8{ hn::MulSub(k(5.0f), addChain(c2, c3, c6), hn::Mul(k(3.0f), addChain(c1, c4, c7, c8, c9))) };
                auto g{ hn::Max(hn::Max(hn::Max(hn::Abs(g1), hn::Abs(g2)), hn::Max(hn::Abs(g3), hn::Abs(g4))),
                                hn::Max(hn::Max(hn::Abs(g5), hn::Abs(g6)), hn::Max(hn::Abs(g7), hn::Abs(g8)))) };
                hn::Store(hn::Mul(g, k(scale)), df, gradient + x);
                break;
            }
        } else {
            auto c1{ hn::LoadU(df, prev2 + x - 2) };
            auto c2{ hn::LoadU(df, prev2 + x - 1) };
            auto c3{ hn::LoadU(df, prev2 + x) };
            auto c4{ hn::LoadU(df, prev2 + x + 1) };
            auto c5{ hn::LoadU(df, prev2 + x + 2) };
            auto c6{ hn::LoadU(df, prev + x - 2) };
            auto c7{ hn::LoadU(df, prev + x - 1) };
            auto c8{ hn::LoadU(df, prev + x) };
            auto c9{ hn::LoadU(df, prev + x + 1) };
            auto c10{ hn::LoadU(df, prev + x + 2) };
            auto c11{ hn::LoadU(df, cur + x - 2) };
            auto c12{ hn::LoadU(df, cur + x - 1) };
            auto c14{ hn::LoadU(df, cur + x + 1) };
            auto c15{ hn::LoadU(df, cur + x + 2) };
            auto c16{ hn::LoadU(df, next + x - 2) };
            auto c17{ hn::LoadU(df, next + x - 1) };
            auto c18{ hn::LoadU(df, next + x) };
            auto c19{ hn::LoadU(df, next + x + 1) };
            auto c20{ hn::LoadU(df, next + x + 2) };
            auto c21{ hn::LoadU(df, next2 + x - 2) };
            auto c22{ hn::LoadU(df, next2 + x - 1) };
            auto c23{ hn::LoadU(df, next2 + x) };
            auto c24{ hn::LoadU(df, next2 + x + 1) };
            auto c25{ hn::LoadU(df, next2 + x + 2) };

            const auto xPos = hn::MulAdd(k(2.0f), addChain(c10, c20, c9, c19), hn::Mul(k(3.0f), hn::Add(c15, c14)));
            const auto xNeg = hn::MulAdd(k(2.0f), addChain(c7, c17, c6, c16), hn::Mul(k(3.0f), hn::Add(c12, c11)));
            const auto yPos = hn::MulAdd(k(2.0f), addChain(c2, c4, c7, c9), hn::Mul(k(3.0f), hn::Add(c3, c8)));
            const auto yNeg = hn::MulAdd(k(2.0f), addChain(c17, c19, c22, c24), hn::Mul(k(3.0f), hn::Add(c18, c23)));
            gx = subChain(addChain(c5, c25, c4, c24, xPos), c2, c22, c1, c21, xNeg);
            gy = subChain(addChain(c1, c5, c6, c10, yPos), c16, c20, c21, c25, yNeg);
        }

        if (op != KIRSCH) {
            gx = hn::Mul(gx, k(scale));
            gy = hn::Mul(gy, k(scale));
            hn::Store(hn::Sqrt(hn::MulAdd(gx, gx, hn::Mul(gy, gy))), df, gradient + x);
        }

        if (direction)
            hn::Store(directionBin(gy, gx), di, direction + x);
    }
}

// Mode 0 after the gradient. Upstream suppresses non-maxima into the blur plane, then runs hysteresis over it with a
// found array and binarizes the pixels it set to FLT_MAX. The result is the set of pixels >= t_l that are 8-connected
// to a pixel >= t_h, whatever the visiting order, so this path computes the same set with less memory traffic: NMS
// classifies each pixel straight into a byte map (0 none, 1 weak, 2 edge; zero border). Strong pixels start
// as edges and tracing promotes connected weak pixels to the same value.
static constexpr uint8_t kWeak{ 1 }, kEdge{ 2 };

// One row of upstream's NMS, classified into the map. up/down are the gradient rows above and below (mirrored at the
// plane's top and bottom, as upstream's halo rows), each with its columns -1 and width mirrored.
HWY_INLINE void nmsRow(const int* _direction, const float* up, const float* row, const float* down, uint8_t* mapRow,
                       const int width, const size_t mapStride, const float t_h, const float t_l) {
    const DF df;
    const DI di;
    const int step{ static_cast<int>(hn::Lanes(df)) };
#if HWY_TARGET != HWY_SVE2_128
    const hn::Rebind<uint8_t, DF> du8;
    const auto one{ hn::Set(di, 1) };
#endif
    // A gradient below the low threshold cannot survive classification. Skip
    // the inactive prefix (often the whole row) without branching in the NMS loop.
    int x = 0;
    while (x < width && hn::AllTrue(df, hn::Lt(hn::Load(df, row + x), k(t_l))))
        x += step;
    std::fill_n(mapRow, x + 1, uint8_t{ 0 });

    for (; x < width; x += step) {
        const auto direction = hn::Load(di, _direction + x);
        const auto horizontal = hn::Max(hn::LoadU(df, row + x + 1), hn::LoadU(df, row + x - 1));
        const auto vertical = hn::Max(hn::LoadU(df, up + x), hn::LoadU(df, down + x));
        const auto rising = hn::Max(hn::LoadU(df, up + x + 1), hn::LoadU(df, down + x - 1));
        const auto falling = hn::Max(hn::LoadU(df, up + x - 1), hn::LoadU(df, down + x + 1));
#if HWY_TARGET == HWY_SVE2_128
        // Keep direction and threshold decisions in predicate registers.
        const auto pg = svptrue_b32();
        const auto high = svcmpge_n_s32(pg, direction, 2);
        const auto low = svcmpne_n_s32(pg, svand_n_s32_x(pg, direction, 1), 0);
        const auto result = svsel_f32(low, svsel_f32(high, falling, rising), svsel_f32(high, vertical, horizontal));
        const auto gradient = hn::Load(df, row + x);
        const auto value = svsel_f32(svcmpge_f32(pg, gradient, result), gradient, k(fltLowest));
        const auto candidates = svcmpge_n_f32(pg, value, t_l);
        const auto edges = svcmpge_n_f32(pg, value, t_h);
        const auto state = svadd_n_u32_m(edges, svdup_n_u32_z(candidates, 1), 1);
        svst1b_u32(pg, mapRow + x + 1, state);
#else
        // Select on the sign bit. Bin bit 1 picks the member of each pair
        // (0/2 and 1/3), then bit 0 selects the axis or diagonal pair.
        const auto high = hn::BitCast(df, hn::ShiftLeft<30>(direction));
        const auto low = hn::BitCast(df, hn::ShiftLeft<31>(direction));
        const auto axis = hn::IfNegativeThenElse(high, vertical, horizontal);
        const auto diag = hn::IfNegativeThenElse(high, falling, rising);
        const auto result = hn::IfNegativeThenElse(low, diag, axis);
        const auto gradient = hn::Load(df, row + x);
        const auto value{ hn::IfThenElse(hn::Ge(gradient, result), gradient, k(fltLowest)) };  // upstream's NMS output
        const auto weak{ hn::IfThenElseZero(hn::RebindMask(di, hn::Ge(value, k(t_l))), one) };
        const auto strong{ hn::IfThenElseZero(hn::RebindMask(di, hn::Ge(value, k(t_h))), one) };
        hn::StoreU(hn::DemoteTo(du8, hn::Add(weak, strong)), du8, mapRow + 1 + x);
#endif
    }
    std::fill(mapRow + 1 + width, mapRow + mapStride, uint8_t{ 0 });  // also clears what the last vector wrote past the row
}

// A depth of one emits each blurred row immediately. Gradient operators wait for
// the last neighbour, reflecting logical image coordinates before mapping to slots.
struct BlurWindow {
    float* blur;
    int width, height;
    ptrdiff_t pitch;
    const TCannyData* d;
    int depth;

    float* row(int y) const noexcept { return blur + pitch * (y % depth); }

    float* mirrored(int y) const noexcept {
        if (y < 0) return row(-y);
        if (y >= height) return row(height - 2 - (y - height));
        return row(y);
    }

    void gradientRow(int y, float* gy, int* bins) const noexcept {
        const int op = d->op;
        const float* prev = mirrored(y - 1);
        const float* next = mirrored(y + 1);
        if (op == PREWITT)
            edgeRow(nullptr, prev, row(y), next, nullptr, gy, bins, width, PREWITT, d->scale);
        else
            edgeRow(op == FDOG ? mirrored(y - 2) : nullptr, prev, row(y), next,
                    op == FDOG ? mirrored(y + 2) : nullptr, gy, bins, width, op, d->scale);
    }

    template<class Emit>
    void consume(int y, Emit emit) const noexcept {
        float* line = row(y);
        const int radius = depth / 2;
        for (int i = 1; i <= radius; ++i) {
            line[-i] = line[i];
            line[width - 1 + i] = line[width - 1 - i];
        }
        if (y >= radius)
            emit(y - radius);
        if (y == height - 1)
            for (int i = height - radius; i < height; ++i)
                emit(i);
    }
};

// Only the byte map survives the plane, so hysteresis can still follow arbitrarily
// long paths across row boundaries.
struct RollingCanny : BlurWindow {
    float* gradient;
    int* direction;
    uint8_t* map;
    ptrdiff_t stride;
    size_t mapStride;
#ifdef TCANNY_PROF
    uint64_t edgeNs = 0;
#endif

    float* g(int y) const noexcept { return gradient + pitch * (y % 3); }
    int* dir(int y) const noexcept { return direction + stride * (y % 3); }

    void edge(int y) const noexcept {
        float* gy = g(y);
        gradientRow(y, gy, dir(y));
        gy[-1] = gy[1];
        gy[width] = gy[width - 2];
        if (y >= 1)
            nmsRow(dir(y - 1), g(y == 1 ? 1 : y - 2), g(y - 1), gy, map + mapStride * y, width, mapStride, d->t_h, d->t_l);
    }

    void complete(int y) noexcept {
#ifdef TCANNY_PROF
        const auto start = tcprof::enabled() ? tcprof::now() : 0;
#endif
        consume(y, [&](int i) { edge(i); });
        if (y == height - 1) {
            nmsRow(dir(y), g(y - 1), g(y), g(y - 1), map + mapStride * height, width, mapStride, d->t_h, d->t_l);
            std::fill_n(map, mapStride, uint8_t{ 0 });
            std::fill_n(map + mapStride * (height + 1), mapStride, uint8_t{ 0 });
        }
#ifdef TCANNY_PROF
        if (start) edgeNs += tcprof::now() - start;
#endif
    }
};

// StoreMaskBits numbers lanes from the low bit of the first byte.
template<class D>
HWY_INLINE uint64_t laneBits(D d, hn::MFromD<D> mask) {
    uint64_t bits = 0;
    hn::StoreMaskBits(d, mask, reinterpret_cast<uint8_t*>(&bits));
#if HWY_IS_BIG_ENDIAN
    bits = __builtin_bswap64(bits);
#endif
    return bits;
}

// A weak component belongs to the output iff it touches a strong pixel. Start DFS only
// at such contacts, not at every strong pixel. A promoted pixel is also a valid seed.
static void traceEdges(uint8_t* map, std::vector<int>& stack, const int width, const int height, const size_t mapStride) noexcept {
    const hn::CappedTag<uint8_t, 64> du;
    const int step{ static_cast<int>(hn::Lanes(du)) };
    const int s{ static_cast<int>(mapStride) };
    const int offsets[]{ -s - 1, -s, -s + 1, -1, 1, s - 1, s, s + 1 };
    stack.clear();

    for (auto y{ 1 }; y <= height; y++) {
        uint8_t* row{ map + mapStride * y };
        // Overlap two lanes so every pixel has both horizontal neighbours in at
        // least one block. Keep the last load inside the row, even on the bottom halo.
        for (int start = 0; start < width; start += step - 2) {
            const int x = std::min(start, s - step);
            const auto mid = hn::LoadU(du, row + x);
            const auto weak = hn::Eq(mid, hn::Set(du, kWeak));
            if (hn::AllFalse(du, weak)) continue;

            // Bit 1 identifies edges even after OR'ing the three rows. Dilating
            // that mask by one lane in either direction covers all eight neighbours.
            const auto above = hn::LoadU(du, row + x - mapStride);
            const auto below = hn::LoadU(du, row + x + mapStride);
            const auto columns = hn::Or(mid, hn::Or(above, below));
            const uint64_t edges = laneBits(du, hn::Gt(columns, hn::Set(du, kWeak)));
            uint64_t bits = laneBits(du, weak) & (edges | (edges << 1) | (edges >> 1));
            while (bits) {
                const int i = x + static_cast<int>(hwy::Num0BitsBelowLS1Bit_Nonzero64(bits));
                bits &= bits - 1;
                if (row[i] != kWeak) continue;  // already reached from an earlier seed
                row[i] = kEdge;
                stack.push_back(s * y + i);
                while (!stack.empty()) {
                    const auto p{ stack.back() };
                    stack.pop_back();
                    for (const auto o : offsets) {
                        auto& m{ map[p + o] };
                        if (m == kWeak) {
                            m = kEdge;
                            stack.push_back(p + o);
                        }
                    }
                }
            }
        }
    }
}

template<typename pixel_t>
static void binarizeEdgeMap(const uint8_t* map, pixel_t* dstp, const int width, const int height, const size_t mapStride,
                            const ptrdiff_t dstStride, const int peak) noexcept {
    const DF df;
    const DI di;
    const hn::Rebind<uint8_t, DF> du8;
    const int step{ static_cast<int>(hn::Lanes(df)) };

    for (auto y{ 0 }; y < height; y++) {
        const uint8_t* row{ map + mapStride * (y + 1) + 1 };
        int x = 0;
        if constexpr (std::is_same_v<pixel_t, uint8_t>) {
            // A byte mask already has the desired 0/255 output. Only use full
            // vectors here, leaving the tail to the original narrow stores.
            const hn::CappedTag<uint8_t, 64> bytes;
            const int lanes = static_cast<int>(hn::Lanes(bytes));
            for (; x <= width - lanes; x += lanes) {
                const auto edge = hn::Eq(hn::LoadU(bytes, row + x), hn::Set(bytes, kEdge));
                hn::StoreU(hn::VecFromMask(bytes, edge), bytes, dstp + x);
            }
        }
        for (; x < width; x += step) {
            const auto edge{ hn::Eq(hn::PromoteTo(di, hn::LoadU(du8, row + x)), hn::Set(di, kEdge)) };

            if constexpr (std::is_same_v<pixel_t, float>) {
                hn::Stream(hn::IfThenElse(hn::RebindMask(df, edge), hn::Set(df, 1.0f), hn::Zero(df)), df, dstp + x);
            } else {
                // 8-bit always writes 255, like upstream.
                const auto value{ hn::Set(di, std::is_same_v<pixel_t, uint8_t> ? 255 : peak) };
                const hn::Rebind<pixel_t, DF> dp;
                hn::StoreU(hn::DemoteTo(dp, hn::IfThenElseZero(edge, value)), dp, dstp + x);
            }
        }
        dstp += dstStride;
    }
}

template<typename pixel_t, bool clampFP>
static void writeRow(const float* input, pixel_t* dstp, int width, int peak) noexcept {
    const DF df;
    const DI di;
    const int step{ static_cast<int>(hn::Lanes(df)) };
    for (int x = 0; x < width; x += step) {
        auto srcp{ hn::LoadU(df, input + x) };

        if constexpr (std::is_same_v<pixel_t, float>) {
            if constexpr (clampFP)
                hn::Stream(hn::Min(hn::Max(srcp, hn::Zero(df)), hn::Set(df, 1.0f)), df, dstp + x);
            else
                hn::Stream(srcp, df, dstp + x);
        } else {
            // Saturating demotion, then (16-bit) the peak; truncation as VCL's truncatei.
            const hn::Rebind<pixel_t, DF> dp;
            auto result{ hn::DemoteTo(dp, hn::ConvertInRangeTo(di, hn::Add(srcp, hn::Set(df, 0.5f)))) };
            if constexpr (std::is_same_v<pixel_t, uint16_t>)
                result = hn::Min(result, hn::Set(dp, static_cast<uint16_t>(peak)));
            hn::StoreU(result, dp, dstp + x);
        }
    }
}

#if defined(__linux__) && (HWY_TARGET == HWY_NEON || HWY_TARGET == HWY_NEON_WITHOUT_AES)
// Unblurred 8-bit Prewitt sums are exact in int16. Convert the differences
// before scaling so the floating-point operations match edgeRow.
static void prewitt8Row(const uint8_t* prev, const uint8_t* cur, const uint8_t* next,
                        float* gradient, int width, float scale) {
    for (int x = 0; x < width; x += 8) {
        const auto read = [&](const uint8_t* row) {
            if (x > 0 && x + 15 <= width) return vld1q_u8(row + x - 1);
            // Only the first ten bytes feed the eight outputs. Zero-fill
            // unused lanes and reflect the immediate neighbour at either end.
            uint8_t tmp[16]{};
            tmp[0] = row[x == 0 ? 1 : x - 1];
            for (int i = 0; i <= 8 && x + i <= width; ++i)
                tmp[i + 1] = row[x + i == width ? width - 2 : x + i];
            return vld1q_u8(tmp);
        };
        const auto a = read(prev), b = read(cur), c = read(next);
        const auto left = [](uint8x16_t r) { return vget_low_u8(r); };
        const auto right = [](uint8x16_t r) { return vget_low_u8(vextq_u8(r, r, 2)); };
        const auto sum = [&](uint8x16_t r) {
            return vaddw_u8(vaddl_u8(left(r), right(r)), vget_low_u8(vextq_u8(r, r, 1)));
        };
        const auto east = vaddw_u8(vaddl_u8(right(a), right(b)), right(c));
        const auto west = vaddw_u8(vaddl_u8(left(a), left(b)), left(c));
        const auto dx = vreinterpretq_s16_u16(vsubq_u16(east, west));
        const auto dy = vreinterpretq_s16_u16(vsubq_u16(sum(a), sum(c)));
        const auto emit = [&](int i, int32x4_t ix, int32x4_t iy) {
            const VF gx = hn::Mul(hn::Mul(VF{vcvtq_f32_s32(ix)}, k(0.5f)), k(scale));
            const VF gy = hn::Mul(hn::Mul(VF{vcvtq_f32_s32(iy)}, k(0.5f)), k(scale));
            hn::Store(hn::Sqrt(hn::MulAdd(gx, gx, hn::Mul(gy, gy))), DF(), gradient + i);
        };
        emit(x, vmovl_s16(vget_low_s16(dx)), vmovl_s16(vget_low_s16(dy)));
        emit(x + 4, vmovl_high_s16(dx), vmovl_high_s16(dy));
    }
}
#endif

// Mode 1 converts the gradient while the row is hot. Mode -1 skips the gradient
// and preserves unclamped float output, even for samples outside [0, 1].
template<typename pixel_t>
struct RollingOutput : BlurWindow {
    float* gradient;
    pixel_t* dst;
    ptrdiff_t dstStride;
#ifdef TCANNY_PROF
    uint64_t gradientNs = 0, outputNs = 0;
#endif

    void complete(int y) noexcept {
        consume(y, [&](int i) {
#ifdef TCANNY_PROF
            auto start = tcprof::enabled() ? tcprof::now() : 0;
#endif
            if (d->mode == 1) {
                gradientRow(i, gradient, nullptr);
#ifdef TCANNY_PROF
                if (start) {
                    const auto end = tcprof::now();
                    gradientNs += end - start;
                    start = end;
                }
#endif
                writeRow<pixel_t, true>(gradient, dst + dstStride * i, width, d->peak);
            } else {
                writeRow<pixel_t, false>(row(i), dst + dstStride * i, width, d->peak);
            }
#ifdef TCANNY_PROF
            if (start) outputNs += tcprof::now() - start;
#endif
        });
    }
};

template<typename pixel_t>
void filter_simd(const VSFrame* src, VSFrame* dst, const TCannyData* const VS_RESTRICT d, TCannyScratch* scratch, const VSAPI* vsapi) noexcept {
    for (auto plane{ 0 }; plane < d->vi->format.numPlanes; plane++) {
        if (d->process[plane]) {
            const auto width{ vsapi->getFrameWidth(src, plane) };
            const auto height{ vsapi->getFrameHeight(src, plane) };
            const auto stride{ vsapi->getStride(src, plane) / d->vi->format.bytesPerSample };
            const auto dstStride{ vsapi->getStride(dst, plane) / d->vi->format.bytesPerSample };
            const auto bgStride{ stride + d->radiusAlign * 2 };
            auto srcp{ reinterpret_cast<const pixel_t*>(vsapi->getReadPtr(src, plane)) };
            auto dstp{ reinterpret_cast<pixel_t*>(vsapi->getWritePtr(dst, plane)) };

            auto blur{ scratch->blur.get() + d->radiusAlign };
            auto gradient{ scratch->gradient.get() + bgStride + d->radiusAlign };
            const auto produce = [&](auto& out, float* temp) {
                if (d->radiusH[plane] && d->radiusV[plane])
                    if constexpr (kBlurRing<pixel_t, true> || (kArmUnroll && std::is_same_v<pixel_t, float>))
                        gaussianBlurUnrolled(srcp, temp, out, width, height, stride, d->radiusH[plane], d->radiusV[plane],
                                             d->weightsH[plane].data(), d->weightsV[plane].data(), scratch->blurRows.get(), tcannyBlurRowsPitch(width));
                    else
                        gaussianBlur(srcp, temp, out, width, height, stride, d->radiusH[plane], d->radiusV[plane],
                                     d->weightsH[plane].data(), d->weightsV[plane].data());
                else if (d->radiusH[plane])
                    gaussianBlurH(srcp, temp, out, width, height, stride, d->radiusH[plane], d->weightsH[plane].data());
                else if (d->radiusV[plane])
                    if constexpr (kBlurRing<pixel_t, false>)
                        gaussianBlurVRing(srcp, out, width, height, stride, d->radiusV[plane], d->weightsV[plane].data(),
                                          scratch->blurRows.get(), tcannyBlurRowsPitch(width));
                    else
                        gaussianBlurV(srcp, out, width, height, stride, d->radiusV[plane], d->weightsV[plane].data());
                else
                    copyPlane(srcp, out, width, height, stride);
            };

            const BlurWindow window{ blur, width, height, bgStride, d, d->mode == -1 ? 1 : tcannyBlurDepth(d->op) };
            CPU_BEGIN_PLANE();
#if defined(__linux__) && (HWY_TARGET == HWY_NEON || HWY_TARGET == HWY_NEON_WITHOUT_AES)
            if constexpr (std::is_same_v<pixel_t, uint8_t>) {
                if (d->mode == 1 && d->op == PREWITT && !d->radiusH[plane] && !d->radiusV[plane]) {
                    for (int y = 0; y < height; ++y) {
                        const auto cur = srcp + y * stride;
                        prewitt8Row(cur + (y ? -stride : stride), cur, cur + (y + 1 == height ? -stride : stride),
                                    gradient, width, d->scale);
                        CPU_END_STAGE(gradient);
                        writeRow<uint8_t, true>(gradient, dstp + y * dstStride, width, d->peak);
                        CPU_END_STAGE(output);
                    }
                    continue;
                }
            }
#endif
            if (d->mode == 0) {
                const auto mapStride{ tcannyEdgeMapStride(width) };
                RollingCanny out{ window, gradient, scratch->direction.get(), scratch->edgeMap.get(), stride, mapStride };
                // The three gradient slots can all be live. Use the spare leading row for the vertical pass.
                produce(out, gradient - bgStride);
#ifdef TCANNY_PROF
                if (stageStart) {
                    const auto end = tcprof::now();
                    scratch->profile->blur.add(end - stageStart - out.edgeNs);
                    scratch->profile->gradientNms.add(out.edgeNs);
                    stageStart = end;
                }
#endif
                traceEdges(scratch->edgeMap.get(), scratch->edgeStack, width, height, mapStride);
                CPU_END_STAGE(trace);
                binarizeEdgeMap(scratch->edgeMap.get(), dstp, width, height, mapStride, dstStride, d->peak);
                CPU_END_STAGE(output);
            } else {
                RollingOutput<pixel_t> out{ window, gradient, dstp, dstStride };
                produce(out, gradient - bgStride);
#ifdef TCANNY_PROF
                if (stageStart) {
                    scratch->profile->blur.add(tcprof::now() - stageStart - out.gradientNs - out.outputNs);
                    scratch->profile->gradient.add(out.gradientNs);
                    scratch->profile->output.add(out.outputNs);
                }
#endif
            }
        }
    }
}

}  // namespace HWY_NAMESPACE
}  // namespace tcanny_simd
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace tcanny_simd {
namespace {
struct Entry {
    int opt;  // the `opt` value that names this target
    int64_t target;
    TCannyFilter filter[3];  // uint8_t, uint16_t, float
};

#define TCANNY_ENTRY(OPT, TARGET, NS) { OPT, TARGET, { NS::filter_simd<uint8_t>, NS::filter_simd<uint16_t>, NS::filter_simd<float> } }
// Best first: opt=0 takes the first one the CPU supports.
constexpr Entry kEntries[]{
#if HWY_TARGETS & HWY_SVE2_128
    TCANNY_ENTRY(0, HWY_SVE2_128, N_SVE2_128),
#endif
#if HWY_TARGETS & HWY_AVX3
    TCANNY_ENTRY(4, HWY_AVX3, N_AVX3),
#endif
#if HWY_TARGETS & HWY_AVX2
    TCANNY_ENTRY(3, HWY_AVX2, N_AVX2),
#endif
#if HWY_TARGETS & HWY_SSE2
    TCANNY_ENTRY(2, HWY_SSE2, N_SSE2),
#endif
// The two NEON targets differ only in AES, which these kernels do not use; a build whose baseline has AES (Apple)
// compiles only HWY_NEON.
#if HWY_TARGETS & HWY_NEON
    TCANNY_ENTRY(0, HWY_NEON, N_NEON),
#endif
#if HWY_TARGETS & HWY_NEON_WITHOUT_AES
    TCANNY_ENTRY(0, HWY_NEON_WITHOUT_AES, N_NEON_WITHOUT_AES),
#endif
    { -1, 0, { nullptr, nullptr, nullptr } },  // never supported; keeps the array non-empty
};
#undef TCANNY_ENTRY
}  // namespace
}  // namespace tcanny_simd

TCannyFilter tcannySelectSimd(int bytesPerSample, int opt, [[maybe_unused]] int mode) {
    using tcanny_simd::kEntries;
    const int index{ bytesPerSample == 1 ? 0 : bytesPerSample == 2 ? 1 : 2 };
    const int64_t supported{ hwy::SupportedTargets() };
#if HWY_ARCH_X86
    for (const auto& e : kEntries) {
        if (opt != 0 && e.opt != opt) continue;
        if (supported & e.target) return e.filter[index];
        if (opt != 0) break;
    }
    if (opt == 0) return nullptr;  // no SIMD target: scalar
    throw std::runtime_error("requested opt is not supported by this CPU");
#else
    if (opt > 1) throw std::runtime_error("SIMD opt requires an x86 CPU");
    for (const auto& e : kEntries) {
        // The predicate path helps edge detection. Prefer NEON for the
        // other modes when available, particularly on integer clips.
        if (e.target == HWY_SVE2_128 && mode != 0 &&
            (supported & HWY_TARGETS & (HWY_NEON | HWY_NEON_WITHOUT_AES))) continue;
        if (supported & e.target) return e.filter[index];
    }
    return nullptr;
#endif
}
#endif  // HWY_ONCE
