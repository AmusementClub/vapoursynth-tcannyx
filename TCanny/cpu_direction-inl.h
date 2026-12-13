// GPL-3.0-or-later; adapted from HomeOfVapourSynthEvolution/VapourSynth-TCanny.
//
// Mode-0 gradient direction bins for cpu_simd.cpp, per Highway target (include after <hwy/highway.h>, once per target).
// directionBinExact is upstream's computation: VCL's atan2, folded to [0, pi], rounded to a multiple of pi/4.
// directionBin gives the same bins without the atan2 when every lane is clearly inside one; tests/direction_test.cpp
// checks the two against each other on every compiled target.

// Per-target include guard (Highway's convention for -inl headers).
#if defined(TCANNY_CPU_DIRECTION_INL_H_) == defined(HWY_TARGET_TOGGLE)
#ifdef TCANNY_CPU_DIRECTION_INL_H_
#undef TCANNY_CPU_DIRECTION_INL_H_
#else
#define TCANNY_CPU_DIRECTION_INL_H_
#endif

#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace tcanny_simd {
namespace HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

// At most 16 floats: the x loops run in whole vectors up to the stride and rely on the 64-byte frame alignment and the
// radiusAlign (16-float) halo of the scratch rows.
using DF = hn::CappedTag<float, 16>;
using DI = hn::RebindToSigned<DF>;
using VF = hn::Vec<DF>;
using VI = hn::Vec<DI>;
using MF = hn::Mask<DF>;

// Same values as M_PIF and M_1_PIF (cpu_reference.h).
constexpr float kPi{ 3.14159265358979323846f };
constexpr float kInvPi{ 0.318309886183790671538f };

HWY_INLINE VF k(float v) { return hn::Set(DF(), v); }

// VCL's if_add: a masked add on AVX-512, a + (mask & b) elsewhere.
HWY_INLINE VF ifAdd(MF m, VF a, VF b) {
#if HWY_TARGET == HWY_AVX3
    return hn::IfThenElse(m, hn::Add(a, b), a);
#else
    return hn::Add(a, hn::IfThenElseZero(m, b));
#endif
}

// VCL's atan_f<VTYPE, 1> (vectormath_trig.h): same constants and operation order, so the mode-0 direction bins match.
// Ported from the Vector Class Library, (c) 2014-2020 Agner Fog, Apache License 2.0.
HWY_INLINE VF atan2Vcl(VF y, VF x) {
    const DF df;
    const DI di;
    const VF x1{ hn::Abs(x) };
    const VF y1{ hn::Abs(y) };
    const MF swapxy{ hn::Gt(y1, x1) };
    VF x2{ hn::IfThenElse(swapxy, y1, x1) };
    VF y2{ hn::IfThenElse(swapxy, x1, y1) };

    const MF bothInfinite{ hn::And(hn::IsInf(x), hn::IsInf(y)) };
    if (!hn::AllFalse(df, bothInfinite)) {
        const VF mone{ hn::Set(df, -1.0f) };
        x2 = hn::IfThenElse(bothInfinite, hn::And(x2, mone), x2);
        y2 = hn::IfThenElse(bothInfinite, hn::And(y2, mone), y2);
    }

    const VF t{ hn::Div(y2, x2) };  // 0/0 gives NaN, replaced below
    const MF notsmal{ hn::Ge(t, hn::Set(df, static_cast<float>(1.41421356237309504880 - 1.))) };
    const VF a{ ifAdd(notsmal, t, hn::Set(df, -1.0f)) };
    const VF b{ ifAdd(notsmal, hn::Set(df, 1.0f), t) };
    const VF s{ hn::IfThenElseZero(notsmal, hn::Set(df, static_cast<float>(0.785398163397448309616))) };
    const VF z{ hn::Div(a, b) };
    const VF zz{ hn::Mul(z, z) };

    // polynomial_3(zz, P0, P1, P2, P3)
    const VF zz2{ hn::Mul(zz, zz) };
    VF re{ hn::MulAdd(hn::MulAdd(hn::Set(df, 8.05374449538E-2f), zz, hn::Set(df, -1.38776856032E-1f)), zz2,
                      hn::MulAdd(hn::Set(df, 1.99777106478E-1f), zz, hn::Set(df, -3.33329491539E-1f))) };
    re = hn::Add(hn::MulAdd(re, hn::Mul(zz, z), z), s);

    re = hn::IfThenElse(swapxy, hn::Sub(hn::Set(df, static_cast<float>(1.57079632679489661923)), re), re);
    re = hn::IfThenElse(hn::Eq(hn::Or(x, y), hn::Zero(df)), hn::Zero(df), re);  // atan2(0, +0) = 0
    const MF signX{ hn::RebindMask(df, hn::Lt(hn::BitCast(di, x), hn::Zero(di))) };  // also for x = -0
    re = hn::IfThenElse(signX, hn::Sub(hn::Set(df, static_cast<float>(3.14159265358979323846)), re), re);
    return hn::Xor(re, hn::And(y, hn::Set(df, -0.0f)));  // sign_combine(re, y)
}

// Upstream: bin = trunc(atan2(gy, gx) folded to [0, pi] * 4 / pi + 0.5), 4 wraps to 0.
// 0 = horizontal gradient, 1 = gx and gy of the same sign, 2 = vertical, 3 = opposite signs.
// Keep the two divisions and polynomial out of the hot gradient loop.
static HWY_NOINLINE VI directionBinExact(VF gy, VF gx) {
    const DF df;
    const DI di;
    auto dr{ atan2Vcl(gy, gx) };
    dr = ifAdd(hn::Lt(dr, hn::Zero(df)), dr, k(kPi));
    const auto bin{ hn::ConvertInRangeTo(di, hn::MulAdd(dr, k(4.0f * kInvPi), k(0.5f))) };
    return hn::IfThenZeroElse(hn::Ge(bin, hn::Set(di, 4)), bin);
}

// Fold into the first octant. Both boundaries reduce to minor = major * tan(pi/8).
// The old upper boundary used tan(3pi/8) * (1 +/- 0.001). After reciprocation the
// larger relative margin is 0.001 / 0.999. Round it up to cover float rounding too.
// Zero gradients map to bin 0. For other tiny, huge, non-finite or ambiguous inputs,
// keep the entire vector on upstream's atan2 path.
HWY_INLINE VI directionBin(VF gy, VF gx) {
    const DF df;
    const DI di;
    constexpr double tanPiOver8 = 0.41421356237309504880;
    constexpr double margin = 0.00101;
    const VF ax = hn::Abs(gx), ay = hn::Abs(gy);
    const VF sum = hn::Add(ax, ay);
    const MF zero = hn::Eq(sum, hn::Zero(df));
    if (hn::AllTrue(df, zero)) return hn::Zero(di);

    const VF major = hn::Max(ax, ay), minor = hn::Min(ax, ay);
    const VF diff = hn::MulSub(major, k(static_cast<float>(tanPiOver8)), minor);
    const MF safe = hn::Gt(hn::Abs(diff), hn::Mul(major, k(static_cast<float>(tanPiOver8 * margin))));
    const MF normal = hn::And(hn::Ge(sum, k(1e-30f)), hn::Le(sum, k(1e30f)));
    if (!hn::AllTrue(df, hn::Or(zero, hn::And(normal, safe))))
        return directionBinExact(gy, gx);

#if HWY_TARGET == HWY_SVE2_128
    const auto pg = svptrue_b32();
    const auto diagonal = svcmplt_n_f32(pg, diff, 0.0f);
    const auto signs = hn::BitCast(di, hn::Xor(gx, gy));
    const auto high = svsel_b(diagonal, svcmplt_n_s32(pg, signs, 0), svcmpgt_f32(pg, ay, ax));
    return svadd_n_s32_m(high, svdup_n_s32_z(diagonal, 1), 2);
#else
    const VI straight = hn::IfThenElseZero(hn::RebindMask(di, hn::Gt(ay, ax)), hn::Set(di, 2));
    // For diagonals the sign XOR supplies bit 1 of the bin (same sign 1, opposite 3).
    const VI signs = hn::BitCast(di, hn::Xor(gx, gy));
    const VI diag = hn::Or(hn::Set(di, 1), hn::And(hn::ShiftRight<30>(signs), hn::Set(di, 2)));
    return hn::IfThenElse(hn::RebindMask(di, hn::Lt(diff, hn::Zero(df))), diag, straight);
#endif
}

}  // namespace HWY_NAMESPACE
}  // namespace tcanny_simd
HWY_AFTER_NAMESPACE();

#endif  // per-target include guard
