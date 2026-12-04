"""Inductor's pointwise ops as FlyDSL code, for the FlyDSL templates.

Values carry their dtype, so promotion and casts are decided here and the
generated code computes on typed FlyDSL scalars (``fx.Float32``, ``fx.Int32``,
...). Math the ROCm device library provides is called through ``fx.math``;
ops whose ATen semantics take more than one expression, and the one-byte float
conversions, are in ``flykernels.pointwise``, which generated code imports as
``RUNTIME_ALIAS``. A template subclasses ``FlyDSLOps`` to say how lines are
emitted, how an op is rejected and what each dtype is computed in.

This runs during lowering, so it must not import FlyDSL or flykernels.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import Any

import torch

from ...ops_handler import DefaultHandler


RUNTIME_MODULE = "flykernels.pointwise"
RUNTIME_ALIAS = "fpw"

FLY_TYPES = {
    torch.float64: "fx.Float64",
    torch.float32: "fx.Float32",
    torch.float16: "fx.Float16",
    torch.bfloat16: "fx.BFloat16",
    # Held as their bytes; see BYTE_FLOATS.
    torch.float8_e4m3fn: "fx.Uint8",
    torch.float8_e5m2: "fx.Uint8",
    torch.float8_e8m0fnu: "fx.Uint8",
    torch.int64: "fx.Int64",
    torch.int32: "fx.Int32",
    torch.int16: "fx.Int16",
    torch.int8: "fx.Int8",
    torch.uint8: "fx.Uint8",
    torch.bool: "fx.Boolean",
}

# One-byte floats, which generated code holds as their bytes and converts with
# the runtime's gfx950 OCP fp8 conversions; e8m0 only reinterprets bytes.
BYTE_FLOATS = {
    torch.float8_e4m3fn: "e4m3",
    torch.float8_e5m2: "e5m2",
    torch.float8_e8m0fnu: None,
}

# Inductor's unary math ops, by the ``fx.math`` function they call.
UNARY_MATH = {
    "exp": "exp",
    "exp2": "exp2",
    "expm1": "expm1",
    "log": "log",
    "log2": "log2",
    "log10": "log10",
    "log1p": "log1p",
    "sqrt": "sqrt",
    "rsqrt": "rsqrt",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "asin": "asin",
    "acos": "acos",
    "atan": "atan",
    "asinh": "asinh",
    "acosh": "acosh",
    "atanh": "atanh",
    "erf": "erf",
    "erfc": "erfc",
    "floor": "floor",
    "ceil": "ceil",
    "trunc": "trunc",
    "round": "roundeven",
}

# Device library functions ``fx.math`` does not wrap, called through the
# runtime's ``ocml``.
OCML_MATH = ("erfinv", "lgamma")

_SMALL_INTS = (torch.int8, torch.int16, torch.uint8)


def fly_type(dtype: torch.dtype) -> str | None:
    """The FlyDSL scalar type values of ``dtype`` are held in, or None."""
    return FLY_TYPES.get(dtype)


def compute_dtype(dtype: torch.dtype) -> torch.dtype:
    """What Inductor computes ``dtype`` in: f32 for narrower floats."""
    if dtype in (torch.float16, torch.bfloat16) or (
        dtype.itemsize == 1 and dtype.is_floating_point
    ):
        return torch.float32
    return dtype


@dataclasses.dataclass(frozen=True)
class FlyDSLValue:
    """A variable or expression of the generated FlyDSL code and its dtype."""

    name: str
    dtype: torch.dtype

    def __str__(self) -> str:
        return self.name


class FlyDSLOps(DefaultHandler):
    """FlyDSL code for Inductor's pointwise ops on values that know their dtype.

    Subclasses implement ``emit`` and may override ``unsupported`` and
    ``compute_dtype``. ``to_dtype`` follows Inductor's Triton code: a cast
    with ``use_compute_types`` only converts to the target's compute dtype,
    and one without it rounds to the target dtype itself.
    """

    # Approximate tanh, for templates that trace with the runtime's fast_math.
    fast_math = False

    def __init__(self) -> None:
        # Decoded one-byte floats, by variable, and the bytes they decode.
        self.encoded: dict[str, Any] = {}

    def emit(self, line: str, dtype: torch.dtype) -> Any:
        """A value of ``dtype`` computed by the expression ``line``."""
        raise NotImplementedError

    def unsupported(self, reason: str) -> Exception:
        """The exception raised for code FlyDSL cannot generate."""
        return NotImplementedError(reason)

    def compute_dtype(self, dtype: torch.dtype) -> torch.dtype:
        return compute_dtype(dtype)

    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if name == "tanh" and self.fast_math:
            # 1 - 2 / (1 + e^2x) on the native exp and reciprocal.
            (x,) = args
            x = self.as_float(x)
            one, two = self.literal(1, x.dtype), self.literal(2, x.dtype)
            return self.emit(
                f"({one} - {two} / ({one} + fx.math.exp({two} * {x})))", x.dtype
            )
        if name in UNARY_MATH:
            (x,) = args
            x = self.as_float(x)
            return self.emit(f"fx.math.{UNARY_MATH[name]}({x})", x.dtype)
        if name in OCML_MATH:
            (x,) = args
            x = self.as_float(x)
            bits = 8 * x.dtype.itemsize
            return self.emit(f"{RUNTIME_ALIAS}.ocml({name!r}, {x}, {bits})", x.dtype)
        raise self.unsupported(f"{name} has no FlyDSL lowering")

    # Values and casts.

    def fly(self, dtype: torch.dtype) -> str:
        fly = fly_type(dtype)
        if fly is None:
            raise self.unsupported(f"FlyDSL code does not support {dtype}")
        return fly

    def value(self, x: Any) -> Any:
        """``x``, with Python scalars made constants."""
        if isinstance(x, bool):
            return self.constant(x, torch.bool)
        if isinstance(x, int):
            return self.constant(x, torch.int64)
        if isinstance(x, float):
            return self.constant(x, torch.float32)
        return x

    def as_float(self, x: Any) -> Any:
        """``x`` as f32, or f64 if it is one, for math."""
        x = self.value(x)
        if x.dtype in (torch.float32, torch.float64):
            return x
        return self.to_dtype(x, torch.float32)

    def cast(self, x: Any, dtype: torch.dtype) -> Any:
        x = self.value(x)
        if x.dtype == dtype:
            return x
        return self.to_dtype(x, dtype)

    def promote(self, *values: Any) -> tuple[Any, ...]:
        values = tuple(self.value(v) for v in values)
        dtype = functools.reduce(torch.promote_types, (v.dtype for v in values))
        dtype = self.compute_dtype(dtype)
        return tuple(self.cast(v, dtype) for v in values)

    def literal(self, value: Any, dtype: torch.dtype) -> str:
        if dtype is torch.bool:
            return f"fx.Boolean({bool(value)})"
        if dtype.is_floating_point:
            value = float(value)
            text = repr(value) if math.isfinite(value) else f"float({str(value)!r})"
            return f"{self.fly(dtype)}({text})"
        return f"{self.fly(dtype)}({int(value)})"

    def constant(self, value: Any, dtype: torch.dtype) -> Any:
        dtype = self.compute_dtype(dtype)
        return self.emit(self.literal(value, dtype), dtype)

    def _convert(self, x: Any, dtype: torch.dtype) -> Any:
        if x.dtype == dtype:
            return x
        if dtype is torch.bool:
            return self.emit(f"({x} != {self.literal(0, x.dtype)})", dtype)
        if x.dtype is torch.bool:
            one, zero = self.literal(1, dtype), self.literal(0, dtype)
            return self.emit(f"{x}.select({one}, {zero})", dtype)
        if dtype in _SMALL_INTS and x.dtype.is_floating_point:
            x = self.emit(f"{x}.to(fx.Int32)", torch.int32)
        return self.emit(f"{x}.to({self.fly(dtype)})", dtype)

    def to_dtype(
        self,
        x: Any,
        dtype: torch.dtype,
        src_dtype: torch.dtype | None = None,
        use_compute_types: bool = True,
    ) -> Any:
        x = self.value(x)
        if dtype in BYTE_FLOATS or x.dtype in BYTE_FLOATS:
            return self.byte_float_cast(x, dtype, use_compute_types)
        if not use_compute_types:
            return self._convert(x, dtype)
        compute = self.compute_dtype(dtype)
        if compute != dtype and not dtype.is_floating_point and dtype is not torch.bool:
            # A narrow integer computed in a wider one wraps to its range.
            x = self._convert(x, dtype)
        return self._convert(x, compute)

    def byte_float_cast(
        self, x: Any, dtype: torch.dtype, use_compute_types: bool
    ) -> Any:
        """Convert to or from a one-byte float, which is held as its byte."""
        if x.dtype == dtype:
            return x
        if x.dtype in BYTE_FLOATS:
            fmt = BYTE_FLOATS[x.dtype]
            if fmt is None:
                raise self.unsupported(f"{x.dtype} values can only be reinterpreted")
            decoded = self.emit(f"{RUNTIME_ALIAS}.decode_{fmt}({x})", torch.float32)
            return self.to_dtype(decoded, dtype, use_compute_types=use_compute_types)
        fmt = BYTE_FLOATS[dtype]
        if fmt is None:
            raise self.unsupported(f"{dtype} values can only be reinterpreted")
        x = self.cast(x, torch.float32)
        byte = self.emit(f"{RUNTIME_ALIAS}.encode_{fmt}({x})", dtype)
        if not use_compute_types:
            return byte
        decoded = self.emit(f"{RUNTIME_ALIAS}.decode_{fmt}({byte})", torch.float32)
        self.encoded[decoded.name] = byte
        return decoded

    def to_byte_float(self, x: Any, dtype: torch.dtype) -> Any:
        """The byte of a value stored as a one-byte float."""
        x = self.value(x)
        encoded = self.encoded.get(x.name)
        if encoded is not None and encoded.dtype == dtype:
            return encoded
        return FlyDSLOps.to_dtype(self, x, dtype, use_compute_types=False)

    def to_dtype_bitcast(
        self, x: Any, dtype: torch.dtype, src_dtype: torch.dtype
    ) -> Any:
        x = self.value(x)
        # The bits of the value in src_dtype itself, not its compute type.
        if src_dtype in BYTE_FLOATS:
            x = self.to_byte_float(x, src_dtype)
        elif x.dtype != src_dtype:
            x = FlyDSLOps.to_dtype(self, x, src_dtype, use_compute_types=False)
        if src_dtype in BYTE_FLOATS or dtype in BYTE_FLOATS:
            # One-byte floats are held as their bytes.
            if src_dtype.itemsize != 1 or dtype.itemsize != 1:
                raise self.unsupported(f"cannot reinterpret {src_dtype} as {dtype}")
            fly = "fx.Int8" if dtype is torch.int8 else "fx.Uint8"
            return self.emit(f"{x}.bitcast({fly})", dtype)
        return self.emit(f"{x}.bitcast({self.fly(dtype)})", dtype)

    def identity(self, x: Any) -> Any:
        return x

    # Arithmetic.

    def _binary(self, a: Any, b: Any, op: str) -> Any:
        a, b = self.promote(a, b)
        return self.emit(f"({a} {op} {b})", a.dtype)

    def _call(self, function: str, *args: Any) -> Any:
        args = self.promote(*args)
        return self.emit(f"{function}({', '.join(map(str, args))})", args[0].dtype)

    def add(self, a: Any, b: Any) -> Any:
        return self._binary(a, b, "+")

    def sub(self, a: Any, b: Any) -> Any:
        return self._binary(a, b, "-")

    def mul(self, a: Any, b: Any) -> Any:
        return self._binary(a, b, "*")

    def truediv(self, a: Any, b: Any) -> Any:
        return self._binary(self.as_float(a), self.as_float(b), "/")

    def div(self, a: Any, b: Any) -> Any:
        return self.truediv(a, b)

    def int_truediv(self, a: Any, b: Any) -> Any:
        return self.truediv(a, b)

    def floordiv(self, a: Any, b: Any) -> Any:
        return self._binary(a, b, "//")

    def truncdiv(self, a: Any, b: Any) -> Any:
        a, b = self.promote(a, b)
        if a.dtype.is_floating_point:
            return self.emit(f"fx.math.trunc({a} / {b})", a.dtype)
        return self._call(f"{RUNTIME_ALIAS}.truncdiv", a, b)

    def mod(self, a: Any, b: Any) -> Any:
        # Truncated, like C: the result has the sign of a.
        return self._binary(a, b, "%")

    def fmod(self, a: Any, b: Any) -> Any:
        return self.mod(a, b)

    def remainder(self, a: Any, b: Any) -> Any:
        return self._call(f"{RUNTIME_ALIAS}.remainder", a, b)

    def neg(self, x: Any) -> Any:
        x = self.value(x)
        return self.emit(f"(-{x})", x.dtype)

    def abs(self, x: Any) -> Any:
        x = self.value(x)
        if x.dtype is torch.bool:
            return x
        return self.emit(f"abs({x})", x.dtype)

    def reciprocal(self, x: Any) -> Any:
        x = self.as_float(x)
        return self.emit(f"({self.literal(1, x.dtype)} / {x})", x.dtype)

    def square(self, x: Any) -> Any:
        return self.mul(x, x)

    def maximum(self, a: Any, b: Any) -> Any:
        a, b = self.promote(a, b)
        if a.dtype is torch.bool:
            return self.emit(f"({a} | {b})", a.dtype)
        if a.dtype.is_floating_point:
            return self.emit(f"{a}.maximumf({b})", a.dtype)
        return self.emit(f"({a} > {b}).select({a}, {b})", a.dtype)

    def minimum(self, a: Any, b: Any) -> Any:
        a, b = self.promote(a, b)
        if a.dtype is torch.bool:
            return self.emit(f"({a} & {b})", a.dtype)
        if a.dtype.is_floating_point:
            return self.emit(f"{a}.minimumf({b})", a.dtype)
        return self.emit(f"({a} < {b}).select({a}, {b})", a.dtype)

    def relu(self, x: Any) -> Any:
        x = self.value(x)
        return self.maximum(x, self.constant(0, x.dtype))

    def sigmoid(self, x: Any) -> Any:
        x = self.as_float(x)
        return self.emit(f"{RUNTIME_ALIAS}.sigmoid({x})", x.dtype)

    def pow(self, a: Any, b: Any) -> Any:
        return self._call("fx.math.powf", self.as_float(a), self.as_float(b))

    def atan2(self, a: Any, b: Any) -> Any:
        return self._call("fx.math.atan2", self.as_float(a), self.as_float(b))

    def copysign(self, a: Any, b: Any) -> Any:
        return self._call("fx.math.copysign", self.as_float(a), self.as_float(b))

    def fma(self, a: Any, b: Any, c: Any) -> Any:
        return self._call("fx.math.fma", self.as_float(a), b, c)

    def sign(self, x: Any) -> Any:
        x = self.value(x)
        if x.dtype is torch.bool:
            return x
        one, zero = self.literal(1, x.dtype), self.literal(0, x.dtype)
        return self.emit(
            f"({x} > {zero}).select({one}, ({x} < {zero}).select(-{one}, {zero}))",
            x.dtype,
        )

    def isnan(self, x: Any) -> Any:
        x = self.value(x)
        if not x.dtype.is_floating_point:
            return self.constant(False, torch.bool)
        return self.emit(f"({x} != {x})", torch.bool)

    def isinf(self, x: Any) -> Any:
        x = self.value(x)
        if not x.dtype.is_floating_point:
            return self.constant(False, torch.bool)
        inf = self.literal(float("inf"), x.dtype)
        return self.emit(f"(abs({x}) == {inf})", torch.bool)

    # Comparisons and logic.

    def _compare(self, a: Any, b: Any, op: str) -> Any:
        a, b = self.promote(a, b)
        if a.dtype is torch.bool and op not in ("==", "!="):
            a, b = self.cast(a, torch.int32), self.cast(b, torch.int32)
        return self.emit(f"({a} {op} {b})", torch.bool)

    def lt(self, a: Any, b: Any) -> Any:
        return self._compare(a, b, "<")

    def le(self, a: Any, b: Any) -> Any:
        return self._compare(a, b, "<=")

    def gt(self, a: Any, b: Any) -> Any:
        return self._compare(a, b, ">")

    def ge(self, a: Any, b: Any) -> Any:
        return self._compare(a, b, ">=")

    def eq(self, a: Any, b: Any) -> Any:
        return self._compare(a, b, "==")

    def ne(self, a: Any, b: Any) -> Any:
        return self._compare(a, b, "!=")

    def _bitwise(self, a: Any, b: Any, op: str) -> Any:
        a, b = self.promote(a, b)
        if a.dtype.is_floating_point:
            raise self.unsupported("bitwise ops on floats")
        return self.emit(f"({a} {op} {b})", a.dtype)

    def logical_and(self, a: Any, b: Any) -> Any:
        return self._bitwise(self.cast(a, torch.bool), self.cast(b, torch.bool), "&")

    def logical_or(self, a: Any, b: Any) -> Any:
        return self._bitwise(self.cast(a, torch.bool), self.cast(b, torch.bool), "|")

    def logical_xor(self, a: Any, b: Any) -> Any:
        return self._bitwise(self.cast(a, torch.bool), self.cast(b, torch.bool), "^")

    def logical_not(self, a: Any) -> Any:
        a = self.cast(a, torch.bool)
        return self.emit(f"({a} ^ fx.Boolean(True))", torch.bool)

    def bitwise_and(self, a: Any, b: Any) -> Any:
        return self._bitwise(a, b, "&")

    def bitwise_or(self, a: Any, b: Any) -> Any:
        return self._bitwise(a, b, "|")

    def bitwise_xor(self, a: Any, b: Any) -> Any:
        return self._bitwise(a, b, "^")

    def bitwise_not(self, a: Any) -> Any:
        a = self.value(a)
        if a.dtype is torch.bool:
            return self.logical_not(a)
        if a.dtype.is_floating_point:
            raise self.unsupported("bitwise ops on floats")
        return self.emit(f"(~{a})", a.dtype)

    def bitwise_left_shift(self, a: Any, b: Any) -> Any:
        return self._bitwise(a, b, "<<")

    def bitwise_right_shift(self, a: Any, b: Any) -> Any:
        return self._bitwise(a, b, ">>")

    def and_(self, a: Any, b: Any) -> Any:
        return self.bitwise_and(a, b)

    def or_(self, a: Any, b: Any) -> Any:
        return self.bitwise_or(a, b)

    def where(self, cond: Any, a: Any, b: Any) -> Any:
        a, b = self.promote(a, b)
        cond = self.cast(cond, torch.bool)
        return self.emit(f"{cond}.select({a}, {b})", a.dtype)

    def combine(self, reduction_type: str, a: Any, b: Any) -> Any:
        if reduction_type == "sum":
            return self.add(a, b)
        if reduction_type == "prod":
            return self.mul(a, b)
        if reduction_type == "max":
            return self.maximum(a, b)
        if reduction_type == "min":
            return self.minimum(a, b)
        if reduction_type == "any":
            return self.logical_or(a, b)
        raise self.unsupported(f"{reduction_type} reductions have no FlyDSL lowering")
