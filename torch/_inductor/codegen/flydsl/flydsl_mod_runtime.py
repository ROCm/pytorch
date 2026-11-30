# mypy: allow-untyped-defs
"""Device helpers for FlyDSL flex score mods, imported by generated code as ``fdu``.

Ops promote mixed f32/i32 operands. ``math`` ops whose AMDGPU lowering is accurate
(exp, log2, sqrt, rsqrt, pow, sin, cos, erf, erfc, the inverse hyperbolics and
rounding) call it, and exp2 calls ``rocdl.exp2`` with denormal scaling. FlyDSL has
no libcall for the rest, or lowers them inaccurately, so log, log10, expm1, log1p,
tanh, sinh, cosh, sigmoid, atan, atan2, asin and acos are built from those.
"""

from __future__ import annotations

import math as _math
import operator

import flydsl.expr as fx
from flydsl.expr import math as fmath, rocdl
from flydsl.expr.numeric import Float as _Float, Integer as _Integer
from flydsl.expr.utils.arith import ArithValue


_LN2 = _math.log(2.0)
_LN10 = _math.log(10.0)
_PI = _math.pi
_PI_2 = _math.pi / 2.0


# Type coercion


def const_f32(v):
    return fx.Float32(float(v))


def const_i32(v):
    return fx.Int32(int(v))


def const_bool(v):
    one = fx.Int32(1)
    return ArithValue(one == fx.Int32(1 if v else 0))


def _is_bool(av) -> bool:
    try:
        return not av.is_float and av.type.width == 1
    except AttributeError:
        return False


def to_f32(x):
    # Integers go through fx.Int32 first: fx.Float32 reads signedness off the class,
    # and operator results come back as bare signless ArithValues.
    if isinstance(x, (bool, int, float)):
        return fx.Float32(float(x))
    if isinstance(x, (_Integer, _Float)):
        return fx.Float32(x)
    av = ArithValue(x)
    if _is_bool(av):
        return fx.Float32(av.select(const_f32(1.0), const_f32(0.0)))
    if not av.is_float:
        return fx.Float32(fx.Int32(av))
    return fx.Float32(av)


def to_i32(x):
    if isinstance(x, (bool, int, float)):
        return fx.Int32(int(x))
    if isinstance(x, (_Integer, _Float)):
        return fx.Int32(x)
    av = ArithValue(x)
    if _is_bool(av):
        return fx.Int32(av.select(const_i32(1), const_i32(0)))
    return fx.Int32(av)


def round_bf16(x):
    return fx.Float32(fx.BFloat16(to_f32(x)))


def round_f16(x):
    return fx.Float32(fx.Float16(to_f32(x)))


def _to_signed(x, bits):
    shift = const_i32(32 - bits)
    shifted = ArithValue(ArithValue(to_i32(x)) << shift)
    return ArithValue(ArithValue(shifted, signed=True) >> shift)


def to_i8(x):
    return _to_signed(x, 8)


def to_i16(x):
    return _to_signed(x, 16)


def to_u8(x):
    return ArithValue(ArithValue(to_i32(x)) & const_i32(0xFF))


def to_bool(x):
    if isinstance(x, (bool, int, float)):
        return const_bool(bool(x))
    av = ArithValue(x)
    if _is_bool(av):
        return av
    zero = const_f32(0.0) if av.is_float else const_i32(0)
    return ArithValue(av != zero)


def _is_float(x) -> bool:
    if isinstance(x, float):
        return True
    if isinstance(x, (bool, int)):
        return False
    try:
        return ArithValue(x).is_float
    except (TypeError, ValueError):
        return False


def _both_bool(a, b) -> bool:
    try:
        return _is_bool(ArithValue(a)) and _is_bool(ArithValue(b))
    except (TypeError, ValueError):
        return False


def _promote2(a, b, *, keep_bool=True):
    # Two i1 operands stay i1 so `&`/`|` of predicates remain selectable. Ordered
    # ops pass keep_bool=False: i1 compares signed, which orders True below False.
    if keep_bool and _both_bool(a, b):
        return ArithValue(a), ArithValue(b)
    if _is_float(a) or _is_float(b):
        return ArithValue(to_f32(a)), ArithValue(to_f32(b))
    return ArithValue(to_i32(a)), ArithValue(to_i32(b))


# Binary arithmetic


def _promoted(op, *, keep_bool=True):
    """``op`` on operands promoted by ``_promote2``."""

    def apply(a, b):
        x, y = _promote2(a, b, keep_bool=keep_bool)
        return ArithValue(op(x, y))

    return apply


add = _promoted(operator.add)
sub = _promoted(operator.sub)
mul = _promoted(operator.mul)
floordiv = _promoted(operator.floordiv)
mod = _promoted(operator.mod)
lt = _promoted(operator.lt, keep_bool=False)
le = _promoted(operator.le, keep_bool=False)
gt = _promoted(operator.gt, keep_bool=False)
ge = _promoted(operator.ge, keep_bool=False)
eq = _promoted(operator.eq)
ne = _promoted(operator.ne)
bitwise_and = _promoted(operator.and_)
bitwise_or = _promoted(operator.or_)
bitwise_xor = _promoted(operator.xor)
bitwise_left_shift = _promoted(operator.lshift)


def truediv(a, b):
    x, y = ArithValue(to_f32(a)), ArithValue(to_f32(b))
    return ArithValue(x / y)


def truncdiv(a, b):
    """Integer division rounding toward zero; ``%`` is the truncated remainder."""
    x, y = _promote2(a, b)
    return ArithValue(ArithValue(x - ArithValue(x % y)) // y)


def remainder(a, b):
    """Python/ATen remainder: the sign follows the divisor."""
    x, y = _promote2(a, b)
    r = ArithValue(x % y)
    zero = const_f32(0.0) if r.is_float else const_i32(0)
    wrong_sign = ArithValue(
        ArithValue(r != zero) & ArithValue((r < zero) != (y < zero))
    )
    return ArithValue(wrong_sign.select(ArithValue(r + y), r))


def maximum(a, b):
    if _both_bool(a, b):
        return logical_or(a, b)
    x, y = _promote2(a, b)
    if x.is_float:
        return ArithValue(x.maximumf(y))
    return ArithValue(ArithValue(x > y).select(x, y))


def minimum(a, b):
    if _both_bool(a, b):
        return logical_and(a, b)
    x, y = _promote2(a, b)
    if x.is_float:
        return ArithValue(x.minimumf(y))
    return ArithValue(ArithValue(x < y).select(x, y))


def pow(a, b):
    x, y = ArithValue(to_f32(a)), ArithValue(to_f32(b))
    return ArithValue(fmath.powf(x, y))


# Comparison and logic


def logical_and(a, b):
    return ArithValue(to_bool(a) & to_bool(b))


def logical_or(a, b):
    return ArithValue(to_bool(a) | to_bool(b))


def logical_xor(a, b):
    return ArithValue(to_bool(a) ^ to_bool(b))


def isnan(x):
    av = ArithValue(x)
    return ArithValue(av != av) if av.is_float else const_bool(False)


def isinf(x):
    av = ArithValue(x)
    if not av.is_float:
        return const_bool(False)
    return ArithValue(ArithValue(fmath.absf(av)) == const_f32(float("inf")))


def logical_not(a):
    return ArithValue(to_bool(a) == const_bool(False))


def bitwise_not(a):
    return ArithValue(~ArithValue(to_i32(a)))


def bitwise_right_shift(a, b):
    # Arithmetic shift, as for Python/ATen signed integers.
    x, y = _promote2(a, b)
    return ArithValue(ArithValue(x, signed=True) >> y)


def where(cond, a, b):
    x, y = _promote2(a, b)
    return ArithValue(to_bool(cond).select(x, y))


# Unary


def neg(x):
    return ArithValue(-ArithValue(x))


def abs(x):
    av = ArithValue(to_f32(x) if _is_float(x) else to_i32(x))
    if av.is_float:
        return ArithValue(fmath.absf(av))
    return ArithValue(fmath.absi(av))


def sign(x):
    """``(0 < x) - (x < 0)`` in the type of ``x``, as Inductor's Triton sign, so
    NaN gives 0."""
    av = ArithValue(x)
    if _is_bool(av):
        return av
    zero, one = (
        (const_f32(0.0), const_f32(1.0))
        if av.is_float
        else (const_i32(0), const_i32(1))
    )
    positive = ArithValue(ArithValue(av > zero).select(one, zero))
    return ArithValue(ArithValue(av < zero).select(ArithValue(-one), positive))


def reciprocal(x):
    return ArithValue(const_f32(1.0) / ArithValue(to_f32(x)))


def sqrt(x):
    return ArithValue(fmath.sqrt(to_f32(x)))


def rsqrt(x):
    return ArithValue(fmath.rsqrt(to_f32(x)))


def exp2(x):
    """exp2 as AMDGPU expands it for f32 with denormals."""
    av = ArithValue(to_f32(x))
    scaled = ArithValue(av < const_f32(-126.0))
    offset = ArithValue(scaled.select(const_f32(64.0), const_f32(0.0)))
    biased = ArithValue(av + offset)
    raw = ArithValue(rocdl.exp2(fx.Float32.ir_type, biased))
    # Scaling by a power of two rounds once, exactly as ldexp does.
    return ArithValue(raw * scaled.select(const_f32(2.0**-64), const_f32(1.0)))


def exp(x):
    return ArithValue(fmath.exp(to_f32(x)))


def expm1(x):
    # Kahan: (u - 1) * x / log(u) cancels the rounding of u = exp(x) near 0.
    u = exp(x)
    um1 = sub(u, const_f32(1.0))
    r = mul(um1, truediv(x, log(u)))
    r = where(eq(u, const_f32(1.0)), to_f32(x), r)
    r = where(eq(um1, const_f32(-1.0)), const_f32(-1.0), r)
    return where(eq(u, const_f32(float("inf"))), u, r)


def log2(x):
    return ArithValue(fmath.log2(to_f32(x)))


def log(x):
    return mul(log2(x), const_f32(_LN2))


def log10(x):
    return mul(log2(x), const_f32(_LN2 / _LN10))


def log1p(x):
    # Goldberg: log(u) * x / (u - 1) cancels the rounding of u = 1 + x.
    u = add(x, const_f32(1.0))
    r = mul(log(u), truediv(x, sub(u, const_f32(1.0))))
    r = where(eq(u, const_f32(1.0)), to_f32(x), r)
    return where(eq(u, const_f32(float("inf"))), u, r)


def floor(x):
    return ArithValue(fmath.floor(to_f32(x)))


def ceil(x):
    return ArithValue(fmath.ceil(to_f32(x)))


def trunc(x):
    return ArithValue(fmath.trunc(to_f32(x)))


def round(x):
    return ArithValue(fmath.roundeven(to_f32(x)))


def sin(x):
    return ArithValue(fmath.sin(to_f32(x)))


def cos(x):
    return ArithValue(fmath.cos(to_f32(x)))


def tanh(x):
    # m / (m + 2) with m = expm1(2|x|) does not cancel for small |x|.
    m = expm1(mul(abs(x), const_f32(2.0)))
    t = truediv(m, add(m, const_f32(2.0)))
    t = where(eq(m, const_f32(float("inf"))), const_f32(1.0), t)
    return fmath.copysign(to_f32(t), to_f32(x), fastmath="none")


def sigmoid(x):
    # exp(-|x|) cannot overflow, so sigmoid(x) = e / (1 + e) keeps its tail for
    # very negative x.
    e = exp(neg(abs(x)))
    s = truediv(const_f32(1.0), add(e, const_f32(1.0)))
    return where(lt(x, const_f32(0.0)), mul(e, s), s)


def _horner(z, coeffs):
    acc = const_f32(coeffs[0])
    for c in coeffs[1:]:
        acc = add(mul(acc, z), const_f32(c))
    return acc


def _half_exp_abs(x):
    """exp(|x|) / 2 as h * (h / 2) with h = exp(|x| / 2), finite as long as
    sinh and cosh are."""
    h = exp(mul(abs(x), const_f32(0.5)))
    return mul(h, mul(h, const_f32(0.5)))


def sinh(x):
    # (m + m / (m + 1)) / 2 with m = expm1(|x|) does not cancel for small |x|.
    m = expm1(abs(x))
    small = mul(add(m, truediv(m, add(m, const_f32(1.0)))), const_f32(0.5))
    half = _half_exp_abs(x)
    large = sub(half, truediv(const_f32(0.25), half))
    result = where(lt(abs(x), const_f32(1.0)), small, large)
    return fmath.copysign(to_f32(result), to_f32(x), fastmath="none")


def cosh(x):
    half = _half_exp_abs(x)
    return add(half, truediv(const_f32(0.25), half))


def asinh(x):
    return ArithValue(fmath.asinh(to_f32(x)))


def acosh(x):
    return ArithValue(fmath.acosh(to_f32(x)))


def atanh(x):
    return ArithValue(fmath.atanh(to_f32(x)))


# Cephes atanf: reduce |x| past tan(pi/8) and tan(3pi/8), then an odd minimax
# polynomial; about 1e-7 relative error.
_ATAN_COEFFS = (
    8.05374449538e-2,
    -1.38776856032e-1,
    1.99777106478e-1,
    -3.33329491539e-1,
)


def atan(x):
    ax = abs(x)
    big = gt(ax, const_f32(2.414213562373095))
    mid = gt(ax, const_f32(0.4142135623730950))
    # Both branches are evaluated, so keep the reciprocal finite at x = 0.
    reduced = where(
        big,
        neg(reciprocal(maximum(ax, const_f32(1.0)))),
        where(
            mid,
            truediv(sub(ax, const_f32(1.0)), add(ax, const_f32(1.0))),
            ax,
        ),
    )
    offset = where(
        big, const_f32(_PI_2), where(mid, const_f32(_PI / 4), const_f32(0.0))
    )
    z = mul(reduced, reduced)
    r = add(offset, add(mul(mul(_horner(z, _ATAN_COEFFS), z), reduced), reduced))
    return fmath.copysign(to_f32(r), to_f32(x), fastmath="none")


def atan2(y, x):
    zero, one = const_f32(0.0), const_f32(1.0)
    ax, ay = abs(x), abs(y)
    ratio = truediv(ay, where(eq(ax, zero), one, ax))
    both_inf = logical_and(
        eq(ax, const_f32(float("inf"))), eq(ay, const_f32(float("inf")))
    )
    angle = atan(where(both_inf, one, ratio))
    angle = where(eq(ax, zero), where(eq(ay, zero), zero, const_f32(_PI_2)), angle)
    x_negative = lt(fmath.copysign(one, to_f32(x), fastmath="none"), zero)
    angle = where(x_negative, sub(const_f32(_PI), angle), angle)
    angle = where(logical_or(ne(x, x), ne(y, y)), add(x, y), angle)
    return fmath.copysign(to_f32(angle), to_f32(y), fastmath="none")


def asin(x):
    # (1 - x)(1 + x) is >= 0 on [-1, 1]; past it, sqrt makes NaN.
    one = const_f32(1.0)
    return atan2(x, sqrt(mul(sub(one, x), add(one, x))))


def acos(x):
    # pi / 2 - asin(x) cancels near x = 1.
    one = const_f32(1.0)
    return mul(atan2(sqrt(sub(one, x)), sqrt(add(one, x))), const_f32(2.0))


def erf(x):
    return ArithValue(fmath.erf(to_f32(x)))


def erfc(x):
    return ArithValue(fmath.erfc(to_f32(x)))


def relu(x):
    return maximum(x, const_f32(0.0) if _is_float(x) else const_i32(0))
