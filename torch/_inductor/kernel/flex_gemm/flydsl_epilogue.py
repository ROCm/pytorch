"""Fuse FlexGEMM epilogues into the gfx950 FlyDSL GEMM.

The FlyDSL GEMM stages each output tile through LDS in the GEMM output dtype,
after which every thread holds vectors of ``VEC`` consecutive columns of one
row (see ``GemmEpilogue`` in the vendored kernel). The epilogue is generated as
straight-line FlyDSL code for one such vector, evaluated once per lane with the
lane's column fixed. Groups of the tile are whole within a vector, so grouped
reductions are unrolled over their lanes and contracted outputs hold one value
per group. Capture loads that do not depend on the row are issued once per tile,
before the LDS round trip.

The epilogue is analyzed by the same code as the TRITON grouped epilogue: it is
lowered on its own with the GEMM result replaced by an input, and every load is
checked against the tile domains before any kernel is built.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import hashlib
import itertools
import logging
import math
from pathlib import Path
from typing import Any, TYPE_CHECKING

import sympy

import torch
from torch.utils._ordered_set import OrderedSet

from ... import config, ir
from ...codegen.common import IndentedBuffer
from ...codegen.flydsl.flydsl_kernel import FlyDSLTemplateKernel
from ...codegen.flydsl.flydsl_template import FlyDSLTemplate
from ...ops_handler import DefaultHandler
from ...select_algorithm import autotune_select_algorithm
from ...utils import sympy_index_symbol
from ...virtualized import OpsValue, V
from ..mm_common import load_kernel_template
from .triton_epilogue import (
    _choose_domain,
    _Dead,
    _EpilogueOps,
    _Output,
    _reject,
    _Static,
    analyze_epilogue,
    EpiloguePlan,
    FlexGemmEpilogueUnsupported,
    FlexGemmGroupedEpilogue,
)


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence


log = logging.getLogger(__name__)

_FLY_TYPES = {
    torch.float64: "fx.Float64",
    torch.float32: "fx.Float32",
    torch.float16: "fx.Float16",
    torch.bfloat16: "fx.BFloat16",
    # Held as their bytes; see _BYTE_FLOATS.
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

_UNARY_MATH = {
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

# Math ops that FlyDSL's math dialect cannot lower on AMDGPU ("no libcall
# available"), called from the ROCm device library instead.
_OCML_MATH = ("tan", "tanh", "sinh", "cosh", "asin", "acos", "atan")

# Accumulator lanes per thread are VEC consecutive columns; this caps the
# vectors the store layout can hand out (16 bytes of the narrowest output).
MAX_VEC = 8


def _print_index(index: sympy.Expr) -> str:
    from ...codegen.common import PythonPrinter

    return PythonPrinter().doprint(index)


# One-byte floats, which the epilogue holds as their bytes and converts with
# the gfx950 OCP fp8 instructions; e8m0 only reinterprets bytes.
_BYTE_FLOATS = {
    torch.float8_e4m3fn: "e4m3",
    torch.float8_e5m2: "e5m2",
    torch.float8_e8m0fnu: None,
}

_BYTE_FLOAT_HELPERS = """\
from flydsl._mlir.extras import types as _epi_T


def _epi_ir(value):
    return value.ir_value() if hasattr(value, "ir_value") else value


def _epi_encode_e4m3(x):
    # Saturate to the largest finite e4m3fn, as torch does; NaN stays NaN.
    x = x.maximumf(fx.Float32(-448.0)).minimumf(fx.Float32(448.0))
    word = fx.rocdl.cvt_pk_fp8_f32(_epi_T.i32(), x, x, fx.Int32(0), False)
    return (fx.Int32(word) & fx.Int32(255)).to(fx.Uint8)


def _epi_encode_e5m2(x):
    word = fx.rocdl.cvt_pk_bf8_f32(
        _epi_T.i32(), _epi_ir(x), _epi_ir(x), _epi_ir(fx.Int32(0)), False
    )
    return (fx.Int32(word) & fx.Int32(255)).to(fx.Uint8)


def _epi_decode_e4m3(byte):
    pair = fx.rocdl.cvt_pk_f32_fp8(
        _epi_T.vector(2, _epi_T.f32()), byte.to(fx.Int32), False
    )
    return fx.Vector(pair)[0]


def _epi_decode_e5m2(byte):
    pair = fx.rocdl.cvt_pk_f32_bf8(
        _epi_T.vector(2, _epi_T.f32()), _epi_ir(byte.to(fx.Int32)), False
    )
    return fx.Vector(pair)[0]
"""


def _fly_type(dtype: torch.dtype) -> str:
    fly = _FLY_TYPES.get(dtype)
    if fly is None:
        raise _reject(f"FlyDSL epilogues do not support {dtype}")
    return fly


def _compute_dtype(dtype: torch.dtype) -> torch.dtype:
    if (
        dtype in (torch.float16, torch.bfloat16)
        or dtype.itemsize == 1
        and (dtype.is_floating_point)
    ):
        return torch.float32
    return dtype


@dataclasses.dataclass(frozen=True)
class _Var:
    """A variable of the generated FlyDSL code and its dtype."""

    name: str
    dtype: torch.dtype

    def __str__(self) -> str:
        return self.name


class _FlyCode:
    """The generated load and store phases, with common subexpressions shared."""

    def __init__(self, vec: int, group: int) -> None:
        self.vec = vec
        self.group = group
        self.load_lines: list[str] = []
        self.body_lines: list[str] = []
        self.loaded: list[str] = []
        self.cache: dict[str, _Var] = {}
        self.counter = itertools.count()
        # Epilogue arguments: (buffer variable, epilogue arg index, tile view).
        self.args: dict[str, tuple[str, int, bool]] = {}
        self.fragments: dict[str, str] = {}
        self.post_lines: list[str] = []
        self.externs: dict[str, str] = {}
        self.vector_views: dict[str, str] = {}
        # Epilogue args viewed as int32 words, by the arg they view; the views
        # follow the num_args epilogue args.
        self.num_args = 0
        self.word_args: dict[int, int] = {}
        self.fast_math = False
        self.byte_floats = False
        # Decoded one-byte floats, by variable, and the bytes they decode.
        self.encoded: dict[str, _Var] = {}

    def extern(self, symbol: str, arity: int, dtype: torch.dtype) -> str:
        """A module-level handle on a scalar function of the device library."""
        name = f"_epi{symbol}"
        if name not in self.externs:
            ty = {torch.float32: "float32", torch.float64: "float64"}[dtype]
            args = ", ".join([repr(ty)] * arity)
            self.externs[name] = (
                f"{name} = _epilogue_ffi({symbol!r}, [{args}], {ty!r}, is_pure=True)"
            )
        return name

    def emit(self, line: str, dtype: torch.dtype, *, hoist: bool = False) -> _Var:
        var = self.cache.get(line)
        if var is not None:
            return var
        if hoist:
            var = _Var(f"l{next(self.counter)}", dtype)
            self.load_lines.append(f"{var} = {line}")
            self.loaded.append(var)
        else:
            var = _Var(f"t{next(self.counter)}", dtype)
            self.body_lines.append(f"{var} = {line}")
        self.cache[line] = var
        return var

    def buffer(self, index: int, *, tile: bool = False) -> str:
        name = f"epi_arg{index}" + ("_tile" if tile else "")
        self.args[name] = (name, index, tile)
        return name

    def word_vectors(self, index: int, words: int) -> str:
        """Epilogue arg index as vectors of int32 words, for vector stores."""
        position = self.word_args.setdefault(index, self.num_args + len(self.word_args))
        buffer = f"epi_word{index}"
        self.args[buffer] = (buffer, position, False)
        name = f"{buffer}_v{words}"
        self.vector_views[name] = f"{name} = fx.flat_divide({buffer}, ({words},))"
        return name

    def fragment(self, dtype: torch.dtype) -> str:
        name = f"epi_out{len(self.fragments)}"
        self.fragments[name] = _fly_type(dtype)
        return name

    @contextlib.contextmanager
    def fast_math_scope(self, code: IndentedBuffer) -> Iterator[None]:
        """Trace the phase with approximate functions and reciprocals.

        NaNs and infinities keep their semantics, so max, min and the
        comparisons still propagate them.
        """
        if not self.fast_math:
            yield
            return
        code.writeline('with _epilogue_fastmath("afn,arcp,contract"):')
        with code.indent():
            yield

    def render(self) -> str:
        prelude = ["epi_col = t.col"]
        if self.group > 1:
            prelude.append(f"epi_cgrp = epi_col // {self.group}")
        else:
            prelude.append("epi_cgrp = epi_col")
        if self.group > self.vec:
            prelude.append(f"epi_crem = epi_col % {self.group}")
        buffers = [
            f"{name} = t.args[{index}]"
            if tile
            else f"{name} = fx.rocdl.make_buffer_tensor(t.args[{index}], max_size=False)"
            for name, index, tile in self.args.values()
        ]
        code = IndentedBuffer()
        header = []
        if self.byte_floats:
            header.append(_BYTE_FLOAT_HELPERS)
        if self.vector_views:
            header.append("from flydsl.expr.typing import Vector as _EpiVector")
        if self.externs:
            header.append("from flydsl.expr.extern import ffi as _epilogue_ffi")
            header.extend(self.externs.values())
        if self.fast_math:
            header.append(
                "from flydsl.expr.utils.arith import fastmath as _epilogue_fastmath"
            )
        if header:
            code.writelines([*header, "", ""])
        code.writeline("def epilogue_load(t):")
        with code.indent(), self.fast_math_scope(code):
            code.writelines(prelude)
            code.writelines(line for line in buffers if "make_buffer_tensor" in line)
            code.writelines(self.load_lines)
            code.writeline(f"return ({''.join(f'{v}, ' for v in self.loaded)})")
        code.writeline("")
        code.writeline("")
        code.writeline("def epilogue_store(t, loaded):")
        with code.indent(), self.fast_math_scope(code):
            code.writeline(f"({''.join(f'{v}, ' for v in self.loaded)}) = loaded")
            code.writelines(prelude)
            code.writelines(buffers)
            code.writelines(self.vector_views.values())
            for name, fly in self.fragments.items():
                code.writeline(f"{name} = fx.make_fragment_like(t.frag, {fly})")
            code.writeline("for epi_v in range_constexpr(t.num_vectors):")
            with code.indent():
                code.writeline("epi_row = t.row(epi_v)")
                code.writelines(self.body_lines)
            code.writelines(self.post_lines)
        return code.getvalue()


class _FlyOps(DefaultHandler):
    """FlyDSL scalar code for Inductor's pointwise ops."""

    def __init__(self, code: _FlyCode) -> None:
        self.code = code

    def emit(self, line: str, dtype: torch.dtype) -> _Var:
        return self.code.emit(line, dtype)

    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if name in _UNARY_MATH:
            (x,) = args
            x = self.as_float(x)
            return self.emit(f"fx.math.{_UNARY_MATH[name]}({x})", x.dtype)
        if name == "tanh" and self.code.fast_math:
            # 1 - 2 / (1 + e^2x) on the native exp and reciprocal.
            (x,) = args
            x = self.as_float(x)
            one, two = self.literal(1, x.dtype), self.literal(2, x.dtype)
            return self.emit(
                f"({one} - {two} / ({one} + fx.math.exp({two} * {x})))", x.dtype
            )
        if name in _OCML_MATH:
            (x,) = args
            x = self.as_float(x)
            if x.dtype not in (torch.float32, torch.float64):
                x = self.to_dtype(x, torch.float32)
            bits = 8 * x.dtype.itemsize
            fn = self.code.extern(f"__ocml_{name}_f{bits}", 1, x.dtype)
            return self.emit(f"{_fly_type(x.dtype)}({fn}({x}))", x.dtype)
        raise _reject(f"ops.{name} has no FlyDSL lowering")

    # Values and casts.

    def as_float(self, x: _Var) -> _Var:
        if x.dtype.is_floating_point:
            return x
        return self.to_dtype(x, torch.float32)

    def cast(self, x: _Var, dtype: torch.dtype) -> _Var:
        if x.dtype == dtype:
            return x
        return self.to_dtype(x, dtype)

    def promote(self, *values: _Var) -> tuple[_Var, ...]:
        dtype = functools.reduce(torch.promote_types, (v.dtype for v in values))
        return tuple(self.cast(v, dtype) for v in values)

    def literal(self, value: Any, dtype: torch.dtype) -> str:
        if dtype is torch.bool:
            return f"fx.Boolean({bool(value)})"
        if dtype.is_floating_point:
            value = float(value)
            text = repr(value) if math.isfinite(value) else f"float({str(value)!r})"
            return f"{_fly_type(dtype)}({text})"
        return f"{_fly_type(dtype)}({int(value)})"

    def constant(self, value: Any, dtype: torch.dtype) -> _Var:
        dtype = _compute_dtype(dtype)
        return self.emit(self.literal(value, dtype), dtype)

    def to_dtype(
        self,
        x: _Var,
        dtype: torch.dtype,
        src_dtype: torch.dtype | None = None,
        use_compute_types: bool = True,
    ) -> _Var:
        if dtype in _BYTE_FLOATS or x.dtype in _BYTE_FLOATS:
            return self.byte_float_cast(x, dtype, use_compute_types)
        compute = _compute_dtype(dtype)
        if use_compute_types and compute is not dtype:
            # Round to the narrow dtype, then compute in its wider type.
            if x.dtype == dtype:
                return self.cast(x, compute)
            narrow = self.emit(f"{x}.to({_fly_type(dtype)})", dtype)
            return self.emit(f"{narrow}.to({_fly_type(compute)})", compute)
        if x.dtype == dtype:
            return x
        if dtype is torch.bool:
            return self.emit(f"({x} != {self.literal(0, x.dtype)})", dtype)
        if x.dtype is torch.bool:
            one, zero = self.literal(1, dtype), self.literal(0, dtype)
            return self.emit(f"{x}.select({one}, {zero})", dtype)
        return self.emit(f"{x}.to({_fly_type(dtype)})", dtype)

    def byte_float_cast(
        self, x: _Var, dtype: torch.dtype, use_compute_types: bool
    ) -> _Var:
        """Convert to or from a one-byte float, which is held as its byte."""
        if x.dtype == dtype:
            return x
        if x.dtype in _BYTE_FLOATS:
            fmt = _BYTE_FLOATS[x.dtype]
            if fmt is None:
                raise _reject(f"{x.dtype} values can only be reinterpreted")
            self.code.byte_floats = True
            decoded = self.emit(f"_epi_decode_{fmt}({x})", torch.float32)
            return self.to_dtype(decoded, dtype, use_compute_types=use_compute_types)
        fmt = _BYTE_FLOATS[dtype]
        if fmt is None:
            raise _reject(f"{dtype} values can only be reinterpreted")
        self.code.byte_floats = True
        x = self.cast(x, torch.float32)
        byte = self.emit(f"_epi_encode_{fmt}({x})", dtype)
        if not use_compute_types:
            return byte
        decoded = self.emit(f"_epi_decode_{fmt}({byte})", torch.float32)
        self.code.encoded[decoded.name] = byte
        return decoded

    def to_byte_float(self, x: _Var, dtype: torch.dtype) -> _Var:
        """The byte of a value stored as a one-byte float."""
        encoded = self.code.encoded.get(x.name)
        if encoded is not None and encoded.dtype == dtype:
            return encoded
        return self.to_dtype(x, dtype, use_compute_types=False)

    def to_dtype_bitcast(
        self, x: _Var, dtype: torch.dtype, src_dtype: torch.dtype
    ) -> _Var:
        # The bits of the value in src_dtype itself, not its compute type.
        if src_dtype in _BYTE_FLOATS:
            x = self.to_byte_float(x, src_dtype)
        elif x.dtype != src_dtype:
            x = self.to_dtype(x, src_dtype, use_compute_types=False)
        if src_dtype in _BYTE_FLOATS or dtype in _BYTE_FLOATS:
            # One-byte floats are held as their bytes.
            if src_dtype.itemsize != 1 or dtype.itemsize != 1:
                raise _reject(f"cannot reinterpret {src_dtype} as {dtype}")
            fly = "fx.Int8" if dtype is torch.int8 else "fx.Uint8"
            return self.emit(f"{x}.bitcast({fly})", dtype)
        return self.emit(f"{x}.bitcast({_fly_type(dtype)})", dtype)

    # Arithmetic.

    def _binary(self, a: _Var, b: _Var, op: str) -> _Var:
        a, b = self.promote(a, b)
        return self.emit(f"({a} {op} {b})", a.dtype)

    def add(self, a: _Var, b: _Var) -> _Var:
        return self._binary(a, b, "+")

    def sub(self, a: _Var, b: _Var) -> _Var:
        return self._binary(a, b, "-")

    def mul(self, a: _Var, b: _Var) -> _Var:
        return self._binary(a, b, "*")

    def truediv(self, a: _Var, b: _Var) -> _Var:
        return self._binary(self.as_float(a), self.as_float(b), "/")

    def div(self, a: _Var, b: _Var) -> _Var:
        return self.truediv(a, b)

    def neg(self, x: _Var) -> _Var:
        return self.emit(f"(-{x})", x.dtype)

    def abs(self, x: _Var) -> _Var:
        return self.emit(f"abs({x})", x.dtype)

    def reciprocal(self, x: _Var) -> _Var:
        x = self.as_float(x)
        return self.emit(f"({self.literal(1, x.dtype)} / {x})", x.dtype)

    def square(self, x: _Var) -> _Var:
        return self.emit(f"({x} * {x})", x.dtype)

    def maximum(self, a: _Var, b: _Var) -> _Var:
        a, b = self.promote(a, b)
        if a.dtype.is_floating_point:
            return self.emit(f"{a}.maximumf({b})", a.dtype)
        return self.emit(f"({a} > {b}).select({a}, {b})", a.dtype)

    def minimum(self, a: _Var, b: _Var) -> _Var:
        a, b = self.promote(a, b)
        if a.dtype.is_floating_point:
            return self.emit(f"{a}.minimumf({b})", a.dtype)
        return self.emit(f"({a} < {b}).select({a}, {b})", a.dtype)

    def relu(self, x: _Var) -> _Var:
        return self.maximum(x, self.constant(0, x.dtype))

    def sigmoid(self, x: _Var) -> _Var:
        x = self.as_float(x)
        one = self.literal(1, x.dtype)
        return self.emit(f"({one} / ({one} + fx.math.exp(-{x})))", x.dtype)

    def pow(self, a: _Var, b: _Var) -> _Var:
        a, b = self.promote(self.as_float(a), self.as_float(b))
        return self.emit(f"fx.math.powf({a}, {b})", a.dtype)

    def fma(self, a: _Var, b: _Var, c: _Var) -> _Var:
        a, b, c = self.promote(a, b, c)
        return self.emit(f"fx.math.fma({a}, {b}, {c})", a.dtype)

    def sign(self, x: _Var) -> _Var:
        one, zero = self.literal(1, x.dtype), self.literal(0, x.dtype)
        return self.emit(
            f"({x} > {zero}).select({one}, ({x} < {zero}).select(-{one}, {zero}))",
            x.dtype,
        )

    def isnan(self, x: _Var) -> _Var:
        return self.emit(f"({x} != {x})", torch.bool)

    def isinf(self, x: _Var) -> _Var:
        inf = self.literal(float("inf"), x.dtype)
        return self.emit(f"(abs({x}) == {inf})", torch.bool)

    # Comparisons and logic.

    def _compare(self, a: _Var, b: _Var, op: str) -> _Var:
        a, b = self.promote(a, b)
        return self.emit(f"({a} {op} {b})", torch.bool)

    def lt(self, a: _Var, b: _Var) -> _Var:
        return self._compare(a, b, "<")

    def le(self, a: _Var, b: _Var) -> _Var:
        return self._compare(a, b, "<=")

    def gt(self, a: _Var, b: _Var) -> _Var:
        return self._compare(a, b, ">")

    def ge(self, a: _Var, b: _Var) -> _Var:
        return self._compare(a, b, ">=")

    def eq(self, a: _Var, b: _Var) -> _Var:
        return self._compare(a, b, "==")

    def ne(self, a: _Var, b: _Var) -> _Var:
        return self._compare(a, b, "!=")

    def _bitwise(self, a: _Var, b: _Var, op: str) -> _Var:
        a, b = self.promote(a, b)
        if a.dtype.is_floating_point:
            raise _reject("bitwise ops on floats")
        return self.emit(f"({a} {op} {b})", a.dtype)

    def logical_and(self, a: _Var, b: _Var) -> _Var:
        return self._bitwise(self.cast(a, torch.bool), self.cast(b, torch.bool), "&")

    def logical_or(self, a: _Var, b: _Var) -> _Var:
        return self._bitwise(self.cast(a, torch.bool), self.cast(b, torch.bool), "|")

    def logical_xor(self, a: _Var, b: _Var) -> _Var:
        return self._bitwise(self.cast(a, torch.bool), self.cast(b, torch.bool), "^")

    def logical_not(self, a: _Var) -> _Var:
        a = self.cast(a, torch.bool)
        return self.emit(f"({a} ^ fx.Boolean(True))", torch.bool)

    def bitwise_and(self, a: _Var, b: _Var) -> _Var:
        return self._bitwise(a, b, "&")

    def bitwise_or(self, a: _Var, b: _Var) -> _Var:
        return self._bitwise(a, b, "|")

    def bitwise_xor(self, a: _Var, b: _Var) -> _Var:
        return self._bitwise(a, b, "^")

    def bitwise_not(self, a: _Var) -> _Var:
        if a.dtype is torch.bool:
            return self.logical_not(a)
        if a.dtype.is_floating_point:
            raise _reject("bitwise ops on floats")
        return self.emit(f"(~{a})", a.dtype)

    def bitwise_left_shift(self, a: _Var, b: _Var) -> _Var:
        return self._bitwise(a, b, "<<")

    def bitwise_right_shift(self, a: _Var, b: _Var) -> _Var:
        return self._bitwise(a, b, ">>")

    def and_(self, a: _Var, b: _Var) -> _Var:
        return self.bitwise_and(a, b)

    def or_(self, a: _Var, b: _Var) -> _Var:
        return self.bitwise_or(a, b)

    def where(self, cond: _Var, a: _Var, b: _Var) -> _Var:
        a, b = self.promote(a, b)
        cond = self.cast(cond, torch.bool)
        return self.emit(f"{cond}.select({a}, {b})", a.dtype)

    def combine(self, reduction_type: str, a: _Var, b: _Var) -> _Var:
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
        raise _reject(f"{reduction_type} reductions have no FlyDSL lowering")


_ROW = sympy_index_symbol("epi_row")
_CGRP = sympy_index_symbol("epi_cgrp")
_CREM = sympy_index_symbol("epi_crem")


class _FlyEpilogueOps(_EpilogueOps):
    """Evaluate epilogue IR one vector lane at a time, emitting FlyDSL code.

    The tile domains' coordinates are rewritten per lane in terms of the
    thread's row and first group, so a lane's position within its group is a
    trace-time constant.
    """

    def __init__(
        self,
        epilogue: FlexGemmGroupedEpilogue,
        code: _FlyCode,
        arg_index: dict[str, int],
    ) -> None:
        self.code = code
        self.fly = _FlyOps(code)
        super().__init__(self.fly, epilogue, kernel=code, acc="acc")
        self.arg_index = arg_index
        self.lane = 0

    # Lane coordinates.

    def lanes(self, domain: Any) -> int:
        grouping = self.epilogue.grouping
        if domain is grouping.reduced:
            return max(self.code.vec // grouping.group, 1)
        return self.code.vec

    @property
    def wide(self) -> bool:
        """Whether a group spans the vectors of several adjacent threads."""
        return self.epilogue.grouping.group > self.code.vec

    def lane_subs(self) -> dict[sympy.Symbol, sympy.Expr]:
        grouping = self.epilogue.grouping
        g, lane, domain = grouping.group, self.lane, self.current
        # A wide group's threads start at epi_crem within it, a narrow
        # group's lanes at multiples of g within the thread's vector.
        first = _CREM + lane if self.wide else sympy.Integer(lane % g)
        if domain is grouping.tile:
            tm, tn = domain.ranges
            return {tm: _ROW, tn: g * (_CGRP + lane // g) + first}
        if domain is grouping.full:
            fm, fg, fr = domain.ranges
            return {fm: _ROW, fg: _CGRP + lane // g, fr: first}
        rm, rg = domain.ranges
        return {rm: _ROW, rg: _CGRP + lane}

    def lane_col(self) -> int:
        """The lane's accumulator column within the thread's vector."""
        grouping = self.epilogue.grouping
        if self.current is grouping.reduced:
            raise AssertionError("reduced lanes span a group of columns")
        return self.lane

    def lane_index(self, index: sympy.Expr) -> sympy.Expr:
        """The index of the current lane, in the thread's row and column group."""
        index = sympy.expand(self.current.simplify(index).xreplace(self.lane_subs()))
        return V.graph.sizevars.simplify(index)

    def print_index(self, index: sympy.Expr) -> str:
        return _print_index(self.lane_index(index))

    def lane_mask(self) -> str:
        grouping = self.epilogue.grouping
        m, n = (int(s) for s in self.epilogue.acc_layout.size)
        g = grouping.group
        if self.current is not grouping.reduced:
            return f"((epi_row < {m}) & (epi_col + {self.lane} < {n}))"
        if self.wide:
            # The group's first thread stores what its threads reduced.
            return f"((epi_row < {m}) & (epi_col < {n}) & (epi_crem == 0))"
        return f"((epi_row < {m}) & ((epi_cgrp + {self.lane}) * {g} < {n}))"

    # Hooks of _EpilogueOps.

    def emit(self, line: str, dtype: torch.dtype, shape: Sequence[str] | None) -> Any:
        return self.code.emit(line, dtype)

    def compute_dtype(self, dtype: torch.dtype) -> torch.dtype:
        return _compute_dtype(dtype)

    def round_to(self, value: Any, dtype: torch.dtype, shape: Sequence[str]) -> Any:
        value = self.materialize(value)
        compute = self.compute_dtype(dtype)
        if compute is dtype:
            return value
        return self.code.emit(
            f"{self.fly.cast(value, compute)}.to({_fly_type(dtype)})"
            f".to({_fly_type(compute)})",
            compute,
        )

    def load(self, name: str, index: sympy.Expr) -> Any:
        epilogue = self.epilogue
        if name == epilogue.acc_name or name in epilogue.local_buffers:
            return super().load(name, index)
        if name not in epilogue.external_names:
            raise _reject(f"epilogue reads {name}, which is not an epilogue input")
        domain = self.current
        index = domain.simplify(index)
        if not domain.within(index):
            raise _reject(f"capture {name} is indexed outside the {domain.name} tile")
        dtype = V.graph.get_dtype(name)
        compute = self.compute_dtype(dtype)
        printed = self.print_index(index)
        line = f"{self.code.buffer(self.arg_index[name])}[{printed}]"
        hoist = "epi_row" not in printed
        if dtype in _BYTE_FLOATS:
            byte = self.code.emit(line, dtype, hoist=hoist)
            return (
                self.fly.cast(byte, compute)
                if dtype is not torch.float8_e8m0fnu
                else byte
            )
        if dtype is torch.bool:
            line = f"({line} != fx.Uint8(0))"
        elif compute is not dtype:
            line += f".to({_fly_type(compute)})"
        return self.code.emit(line, compute, hoist="epi_row" not in printed)

    def acc_value(self, coords: Sequence[sympy.Expr]) -> Any:
        return self.acc_lane(self.lane_col())

    def acc_lane(self, col: int) -> _Var:
        vec = self.code.vec
        return self.code.emit(
            f"t.frag[epi_v * {vec} + {col}].to(fx.Float32)", torch.float32
        )

    def load_acc_lane(self, index: sympy.Expr) -> Any:
        epilogue = self.epilogue
        grouping = epilogue.grouping
        reduced = grouping.reduced
        if grouping.axis != 1:
            raise _reject("the GEMM result is read on the reduced tile")
        if self.wide:
            raise _reject(
                "the GEMM result is read on the reduced tile of a group wider "
                "than a thread's vector"
            )
        rm, rg = reduced.ranges
        group_start = epilogue.acc_layout.make_indexer()([rm, rg * grouping.group])
        lane = reduced.simplify(sympy.expand(index - group_start))
        if not (isinstance(lane, sympy.Integer) and 0 <= lane < grouping.group):
            raise _reject(
                "the epilogue reads the GEMM result on the reduced tile at an "
                f"index that is not a fixed lane of its group: {index}"
            )
        return self.acc_lane(self.lane * grouping.group + int(lane))

    def load_local(self, buffer: ir.Buffer, index: sympy.Expr) -> Any:
        domain = self.current
        coords = domain.coords(buffer.get_size())
        if coords is None or not domain.same_index(
            index, buffer.get_layout().make_indexer()(coords)
        ):
            raise _reject(
                f"intermediate {buffer.get_name()} of shape {list(buffer.get_size())} "
                f"is read off the {domain.name} tile"
            )
        data = buffer.data if isinstance(buffer, ir.ComputedBuffer) else None
        if isinstance(data, ir.Reduction):
            grouping = self.epilogue.grouping
            if domain is grouping.tile:
                raise _reject("reductions are read on the grouped tile")
            groups = self.reduce(buffer.get_name(), data)
            if domain is grouping.reduced:
                return groups[self.lane]
            return groups[self.lane // grouping.group]
        if isinstance(data, ir.Pointwise):
            return self.round_to(data.inner_fn(coords), data.dtype, ())
        raise _reject(f"intermediate {buffer.get_name()} is not pointwise")

    def reduce(self, name: str, reduction: ir.Reduction) -> Any:
        if name in self.reduced_values:
            return self.reduced_values[name]
        grouping = self.epilogue.grouping
        full = grouping.full
        index = full.coords(reduction.ranges)
        reduction_ranges = list(reduction.reduction_ranges)
        rindex: list[sympy.Expr] = [
            sympy.S.Zero
            if V.graph.sizevars.statically_known_equals(size, 1)
            else grouping.lane
            for size in reduction_ranges
        ]
        if (
            index is None
            or rindex.count(grouping.lane) != 1
            or not V.graph.sizevars.statically_known_equals(
                reduction_ranges[rindex.index(grouping.lane)], grouping.group
            )
            or any(grouping.lane in coord.free_symbols for coord in index)
        ):
            raise _reject(f"reduction {name} does not reduce one group of the tile")
        g = grouping.group
        vec = self.code.vec
        groups = []
        saved = self.lane
        with self.in_domain(full):
            # A wide group's lanes in this thread are all of its vector.
            lanes = min(g, vec)
            for group in range(vec // lanes):
                result = None
                for lane in range(group * lanes, (group + 1) * lanes):
                    self.lane = lane
                    value = self.materialize(reduction.inner_fn(index, rindex))
                    value = self.fly.cast(value, self.compute_dtype(reduction.dtype))
                    result = (
                        value
                        if result is None
                        else self.fly.combine(reduction.reduction_type, result, value)
                    )
                if self.wide:
                    result = self.butterfly(reduction.reduction_type, result, g // vec)
                groups.append(result)
        self.lane = saved
        with self.in_domain(grouping.reduced):
            groups = [self.round_to(value, reduction.dtype, ()) for value in groups]
        self.reduced_values[name] = groups
        return groups

    def butterfly(self, reduction_type: str, value: _Var, threads: int) -> _Var:
        """Combine a value across a group's adjacent threads, in each of them."""
        fly = self.fly
        shuffled = fly.cast(value, torch.int32) if value.dtype is torch.bool else value
        offset = 1
        while offset < threads:
            other = self.code.emit(
                f"{shuffled}.shuffle_xor({offset}, 64)", shuffled.dtype
            )
            if value.dtype is torch.bool:
                other = fly.cast(other, torch.bool)
            value = fly.combine(reduction_type, value, other)
            shuffled = (
                fly.cast(value, torch.int32) if value.dtype is torch.bool else value
            )
            offset *= 2
        return value

    def materialize(self, value: Any) -> Any:
        while isinstance(value, OpsValue):
            value = value.value
        if isinstance(value, _Dead):
            other = value.other
            return self.fly.constant(
                other, torch.float32 if isinstance(other, float) else torch.int64
            )
        if not isinstance(value, _Static):
            return value
        if isinstance(value.value, bool):
            return self.fly.constant(value.value, torch.bool)
        printed = self.print_index(value.value)
        fly = _fly_type(value.dtype)
        if "epi_" not in printed:
            return self.code.emit(f"{fly}({printed})", value.dtype)
        # Index math runs in int32; _flydsl_rejection bounds every tensor.
        if value.dtype is torch.int32:
            return self.code.emit(f"({printed})", value.dtype)
        return self.code.emit(f"({printed}).to({fly})", value.dtype)

    # Outputs.

    def store_value(
        self, output: _Output, value: _Var, layout: ir.Layout, coords: Any
    ) -> None:
        """Store one lane of an output, through a tile fragment if it can."""
        dtype = layout.dtype
        if value.dtype is not dtype:
            value = self.fly.cast(value, self.compute_dtype(dtype))
        fragment = self.fragments.get(id(output))
        if fragment is not None:
            self.code.body_lines.append(
                f"{fragment}[epi_v * {self.code.vec} + {self.lane}] = "
                f"{value}.to({_fly_type(dtype)})"
            )
            return
        index = self.lane_index(layout.make_indexer()(coords))
        self.pending.append((index, value, self.lane_mask()))

    def flush_stores(self, output: _Output) -> None:
        """Store an output's lanes, in 16-byte vectors where they line up."""
        pending, self.pending = self.pending, []
        if not pending:
            return
        layout = self.output_layout(output)
        dtype = layout.dtype
        buf = self.code.buffer(self.output_arg(output))
        extent = self.output_extent(output)
        if dtype is torch.bool:
            fly = "fx.Uint8"
            stored = [f"{v}.select(fx.Uint8(1), fx.Uint8(0))" for _, v, _ in pending]
        elif dtype in _BYTE_FLOATS:
            fly = "fx.Uint8"
            stored = [str(self.fly.to_byte_float(v, dtype)) for _, v, _ in pending]
        else:
            fly = _fly_type(dtype)
            stored = [f"{v}.to({fly})" for _, v, _ in pending]
        chunks = self.vector_chunks([index for index, _, _ in pending], dtype)
        if chunks is None:
            for (index, _, mask), value in zip(pending, stored):
                self.code.body_lines.append(
                    f"{buf}[{mask}.select({_print_index(index)}, {extent})] = {value}"
                )
            return
        chunk, groups = chunks
        itemsize = 1 if dtype is torch.bool else dtype.itemsize
        words = chunk * itemsize // 4
        vbuf = self.code.word_vectors(self.output_arg(output), words)
        words_extent = extent * itemsize // 4
        base = _print_index(pending[0][0])
        m, n = (int(s) for s in self.epilogue.acc_layout.size)
        # All lanes of a thread share its row and, as N % vec == 0, its validity.
        mask = f"((epi_row < {m}) & (epi_col < {n}))"
        for group, lanes in groups.items():
            values = ", ".join(stored[i] for i in lanes)
            index = f"({base}) // {chunk}" + (f" + {group}" if group else "")
            self.code.body_lines.append(
                f"{vbuf}[None, {mask}.select({index}, {words_extent // words})]"
                f".store(_EpiVector.from_elements([{values}], {fly})"
                ".bitcast(fx.Int32))"
            )

    def vector_chunks(
        self, indices: list[sympy.Expr], dtype: torch.dtype
    ) -> tuple[int, dict[int, list[int]]] | None:
        """Split lane indices into aligned runs of a vector store, if they are."""
        m, n = (int(s) for s in self.epilogue.acc_layout.size)
        vec, g = self.code.vec, self.epilogue.grouping.group
        if n % vec:
            return None
        offsets = []
        for index in indices:
            offset = sympy.expand(index - indices[0])
            if not isinstance(offset, sympy.Integer):
                return None
            offsets.append(int(offset))
        # The thread's column group starts at a multiple of vec // g.
        try:
            poly = sympy.Poly(indices[0], _ROW, _CGRP, _CREM)
        except sympy.PolynomialError:
            return None
        if poly.total_degree() > 1 or not all(
            isinstance(c, sympy.Integer) for c in poly.coeffs()
        ):
            return None
        row = int(poly.coeff_monomial(_ROW))
        cgrp = int(poly.coeff_monomial(_CGRP)) * max(vec // g, 1)
        # A wide group's threads start at multiples of vec within it.
        crem = int(poly.coeff_monomial(_CREM)) * vec
        const = int(poly.coeff_monomial(1))
        itemsize = 1 if dtype is torch.bool else dtype.itemsize
        chunk = 16 // itemsize
        while chunk > 1 and chunk * itemsize >= 4:
            if all(c % chunk == 0 for c in (row, cgrp, crem, const)):
                groups: dict[int, list[int | None]] = {}
                for lane, offset in enumerate(offsets):
                    slots = groups.setdefault(offset // chunk, [None] * chunk)
                    if slots[offset % chunk] is not None:
                        return None
                    slots[offset % chunk] = lane
                if all(None not in slots for slots in groups.values()):
                    return chunk, groups  # type: ignore[return-value]
            chunk //= 2
        return None

    def emit_output(self, output: _Output) -> str | None:
        domain = self.epilogue.domain(output.domain)
        layout = self.output_layout(output)
        if output.lanes > 1:
            self.emit_expanded(output)
            return None
        coords = domain.coords(layout.size)
        if coords is None:
            raise AssertionError("outputs are planned on a domain they map onto")
        with self.in_domain(domain):
            for lane in range(self.lanes(domain)):
                self.lane = lane
                value = self.materialize(self.evaluate(output.node, domain))
                self.store_value(output, value, layout, coords)
            self.flush_stores(output)
        return None

    def emit_expanded(self, output: _Output) -> Any:
        tile = self.epilogue.grouping.tile
        tm, tn = tile.ranges
        n = self.epilogue.acc_layout.size[1]
        layout = self.output_layout(output)
        with self.in_domain(tile):
            loader = output.node.make_loader()
            for lane in range(self.lanes(tile)):
                self.lane = lane
                for k in range(output.lanes):
                    col = tn + k * n if output.chunked else output.lanes * tn + k
                    value = self.materialize(loader([tm, col]))
                    self.store_value(output, value, layout, [tm, col])
            self.flush_stores(output)
        return None


class FlexGemmFlyDSLKernel(FlyDSLTemplateKernel):
    """Names the epilogue inputs, which follow the mainloop inputs."""

    def gen_defines(self, **kwargs: Any) -> str:
        kwargs.pop("EPILOGUE_SOURCE", None)
        return super().gen_defines(**kwargs)

    def render(self, template: Any, **kwargs: Any) -> Any:
        from torch._inductor.select_algorithm import PartialRender

        rendered = template.render(
            kernel_name=self.kernel_name,
            input_nodes=self.input_nodes,
            output_node=self.output_node,
            def_kernel=self.def_kernel,
            gen_defines=lambda: self.gen_defines(**kwargs),
            get_output=self.get_output,
            epilogue_inputs=self.epilogue_inputs,
            **kwargs,
        )
        return PartialRender(self.gen_imports() + rendered, self.render_hooks)

    def epilogue_inputs(self) -> str:
        def hook() -> str:
            arg_defs, call_args, _, _ = self.args.python_argdefs()
            output = self.output_node.get_name()
            names = [
                arg_def.full_name()
                for arg_def, call_arg in zip(arg_defs, call_args)
                if arg_def.full_name() not in self._seen_input_args
                and call_arg != output
            ]
            return f"({''.join(f'{name}, ' for name in names)})"

        self.render_hooks["<EPILOGUE_INPUTS>"] = hook
        return "<EPILOGUE_INPUTS>"


class FlexGemmFlyDSLTemplate(FlyDSLTemplate):
    kernel_type = FlexGemmFlyDSLKernel


flex_gemm_flydsl_template = FlexGemmFlyDSLTemplate(
    name="flex_gemm_flydsl",
    source=load_kernel_template("flydsl_flex_gemm")
    + r"""

def {{kernel_name}}_precompile(
    precompile_shapes,
    precompile_strides,
    precompile_dtypes,
    device_index=0,
    device_capability=None,
    flydsl_gpu_arch=None,
):
    env_updates = {"COMPILE_ONLY": "1", "FLYDSL_COMPILE_ONLY": "1"}
    if flydsl_gpu_arch is not None:
        env_updates["FLYDSL_GPU_ARCH"] = flydsl_gpu_arch

    with temporary_env(env_updates):
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():

            def _fake(shape, stride, dtype):
                return torch.empty_strided(
                    tuple(shape), tuple(stride), dtype=getattr(torch, dtype), device="cpu"
                )

            names = ("mat1", "mat2"{% if IS_MXFP %}, "scale_a", "scale_b"{% endif %})
            args = [
                _fake(precompile_shapes[name], precompile_strides[name], precompile_dtypes[name])
                for name in names
            ]
            args += [_fake(*meta) for meta in EPILOGUE_ARG_META]
            args.append(
                _fake(
                    precompile_shapes["output"],
                    precompile_strides["output"],
                    precompile_dtypes["output"],
                )
            )
            {{kernel_name}}_main(*args, stream=0)
""",
)


@functools.cache
def _vendored_kernel_hash() -> str:
    from ..vendored_templates.flydsl.kernels import gemm_gfx950

    return hashlib.sha256(Path(gemm_gfx950.__file__).read_bytes()).hexdigest()


def _is_row_major_tile(layout: ir.Layout, m: int, n: int) -> bool:
    sizevars = V.graph.sizevars
    return (
        len(layout.size) == 2
        and sizevars.statically_known_equals(layout.size[0], m)
        and sizevars.statically_known_equals(layout.size[1], n)
        and sizevars.statically_known_equals(layout.stride[1], 1)
        and sizevars.statically_known_equals(layout.stride[0], n)
        and sizevars.statically_known_equals(layout.offset, 0)
    )


def _storage_extent(layout: ir.Layout) -> int:
    sizevars = V.graph.sizevars
    extent = 1 + sum(
        (int(sizevars.optimization_hint(size)) - 1)
        * int(sizevars.optimization_hint(stride))
        for size, stride in zip(layout.size, layout.stride)
    )
    return extent + int(sizevars.optimization_hint(layout.offset))


class _FlyEpilogueGen(_FlyEpilogueOps):
    """Plans output stores and generates the epilogue for one vector width."""

    def __init__(
        self,
        plan: EpiloguePlan,
        epilogue: FlexGemmGroupedEpilogue,
        vec: int,
        args: list[ir.IRNode],
        tile_args: OrderedSet[int],
    ) -> None:
        self.plan = plan
        code = _FlyCode(vec, epilogue.grouping.group)
        code.num_args = len(args) + 1
        arg_index = {node.get_name(): i for i, node in enumerate(args)}
        super().__init__(epilogue, code, arg_index)
        self.args = args
        self.tile_args = tile_args
        self.fragments: dict[int, str] = {}
        # Lanes of the output being emitted: (index, value, lane mask).
        self.pending: list[tuple[sympy.Expr, _Var, str]] = []

    def output_layout(self, output: _Output) -> ir.Layout:
        return self.plan.main_layout if output.target is None else output.layout

    def output_arg(self, output: _Output) -> int:
        if output.target is None:
            return len(self.args)
        return self.arg_index[output.target.get_name()]

    def output_extent(self, output: _Output) -> int:
        return _storage_extent(self.output_layout(output))

    def generate(self) -> str:
        epilogue = self.epilogue
        m, n = (int(s) for s in epilogue.acc_layout.size)
        acc_dtype = epilogue.acc_dtype
        for output in epilogue.outputs:
            layout = self.output_layout(output)
            # Without grouping the reduced lanes are the tile lanes.
            if (
                output.lanes == 1
                and (output.domain != "reduced" or epilogue.grouping.group == 1)
                and layout.dtype == acc_dtype
                and _is_row_major_tile(layout, m, n)
            ):
                fragment = self.code.fragment(layout.dtype)
                self.fragments[id(output)] = fragment
                if output.target is None:
                    dest = "t.out"
                else:
                    index = self.output_arg(output)
                    self.tile_args.add(index)
                    dest = f"t.partition_output({self.code.buffer(index, tile=True)})"
                self.code.post_lines.append(
                    f"fx.copy(t.r2g, {fragment}, {dest}, pred=t.pred)"
                )
        with V.set_ops_handler(self):
            for output in epilogue.outputs:
                self.emit_output(output)
        return self.code.render()


# FlexGEMM MX data formats and the FlyDSL GEMM's names for them.
_MXFP_FORMATS = {"e4m3": "mxfp8", "e2m1": "mxfp4"}


def _flydsl_rejection(plan: EpiloguePlan) -> str | None:
    sizevars = V.graph.sizevars
    if plan.mx is None and plan.acc_dtype not in (torch.bfloat16, torch.float16):
        return f"the FlyDSL GEMM does not support {plan.acc_dtype} operands"
    if plan.mx is not None and plan.mx.format not in _MXFP_FORMATS:
        return f"the FlyDSL GEMM does not support {plan.mx.format} MX operands"
    if plan.mx is not None and plan.acc_dtype not in (torch.bfloat16, torch.float16):
        return f"the FlyDSL MX GEMM does not output {plan.acc_dtype}"
    if plan.alpha != 1:
        return "addmm alpha must be 1"
    if plan.grouping.axis != 1 and plan.grouping.group != 1:
        return "FlyDSL epilogues group columns only"
    group = plan.grouping.group
    if group > MAX_VEC and (group & (group - 1) or group > 64 * MAX_VEC):
        return (
            f"groups wider than {MAX_VEC} columns must be a power of two of at "
            f"most {64 * MAX_VEC} columns, got {group}"
        )
    for size in (plan.m, plan.n, plan.k):
        if not isinstance(sizevars.simplify(size), sympy.Integer):
            return "FlyDSL FlexGEMM needs static shapes"
    if plan.bias is not None:
        bias = plan.bias_input
        if not (
            plan.beta == 1
            and isinstance(bias, ir.Buffer)
            and bias.get_dtype() == plan.acc_dtype
            and len(bias.get_size()) == 1
            and sizevars.statically_known_equals(bias.get_size()[0], plan.n)
            and sizevars.statically_known_equals(bias.get_stride()[0], 1)
        ):
            return "addmm bias must be a contiguous [N] vector of the output dtype"
    names = [node.get_name() for node in plan.main_inputs]
    if any(capture.get_name() in names for capture in plan.captures):
        return "the epilogue reads a GEMM operand"
    for node in [*plan.captures, plan.main_layout]:
        layout = node if isinstance(node, ir.Layout) else node.get_layout()
        if any(
            not isinstance(sizevars.simplify(e), sympy.Integer)
            for e in (*layout.size, *layout.stride, layout.offset)
        ):
            return "epilogue tensors need static layouts"
        if _storage_extent(layout) * layout.dtype.itemsize >= 2**31:
            return "epilogue tensors must span less than 2 GiB"
    return None


def _flydsl_configs(plan: EpiloguePlan, autotune: bool) -> list[dict[str, Any]]:
    from ..mm import get_flydsl_mm_template_kwargs, get_flydsl_mxfp_template_kwargs

    layout = ir.FixedLayout(
        plan.device, plan.acc_dtype, [plan.m, plan.n], [plan.n, sympy.S.One]
    )
    with config.patch(
        max_autotune=True,
        max_autotune_gemm_backends="FLYDSL",
        max_autotune_gemm_search_space="DEFAULT",
        flydsl_enable_autotuning=True,
    ):
        if plan.mx is None:
            configs = get_flydsl_mm_template_kwargs(
                layout, *plan.main_inputs[:2], True, True
            )
        else:
            configs = get_flydsl_mxfp_template_kwargs(
                _MXFP_FORMATS[plan.mx.format], layout, *plan.main_inputs
            )
    group = plan.grouping.group if plan.grouping.axis == 1 else 1
    configs = [
        c
        for c in configs
        if (vec := _vec_size(plan, c)) is not None and _fits_groups(vec, group, c)
    ]
    configs.sort(key=functools.partial(_config_rank, plan))
    return configs if autotune else configs[:FLYDSL_DEFAULT_CHOICES]


def _config_rank(plan: EpiloguePlan, c: dict[str, Any]) -> tuple[Any, ...]:
    """Rank configs by modeled time on gfx950, as measured on its default set.

    A GEMM runs in rounds of one tile per CU, each taking about the tile's
    area; among equal times larger tiles win. 256x256 tiles run best
    half-tile-interleaved, smaller ones staged with deeper pipelines.
    """
    m, n = (int(V.graph.sizevars.optimization_hint(s)) for s in (plan.m, plan.n))
    cus = torch.cuda.get_device_properties(plan.device).multi_processor_count
    area = c["TILE_M"] * c["TILE_N"]
    tiles = -(-m // c["TILE_M"]) * -(-n // c["TILE_N"])
    hti = c["USE_HALF_TILE_INTERLEAVED"]
    return (
        -(-tiles // cus) * area,
        -area,
        hti != (area >= 256 * 256),
        -c["STAGES"],
        -c["GROUP_M"],
    )


FLYDSL_DEFAULT_CHOICES = 4


def _fits_groups(vec: int, group: int, kwargs: dict[str, Any]) -> bool:
    """Whether a thread's vectors line up with the column groups.

    A group no wider than a vector lies within it; a wider one spans the
    vectors of adjacent threads of one store row and wave.
    """
    if group <= vec:
        return vec % group == 0
    store_n = kwargs["TILE_N"] // (2 if kwargs["USE_HALF_TILE_INTERLEAVED"] else 1)
    return group % vec == 0 and store_n % group == 0 and group // vec <= 64


def _vec_size(plan: EpiloguePlan, kwargs: dict[str, Any]) -> int | None:
    from ..vendored_templates.flydsl.kernels import gemm_gfx950

    try:
        param = gemm_gfx950.make_gemm_gfx950_param(
            dtype_id=kwargs["GEMM_DTYPE_ID"],
            out_dtype_id=kwargs.get("OUT_DTYPE_ID"),
            tile_m=kwargs["TILE_M"],
            tile_n=kwargs["TILE_N"],
            tile_k=kwargs["TILE_K"],
            stages=kwargs["STAGES"],
            m_waves=kwargs["M_WAVES"],
            n_waves=kwargs["N_WAVES"],
            group_m=kwargs["GROUP_M"],
            use_half_tile_interleaved=kwargs["USE_HALF_TILE_INTERLEAVED"],
        )
    except ValueError:
        return None
    return param.cshuffle_r2g_vec_size


def _lower(
    body_gemm_op: Any,
    subgraph: Any,
    args: Sequence[Any],
    *,
    autotune: bool,
    fast_math: bool,
) -> Any:
    from .lowering import flex_gemm_autotune_view_input
    from ..vendored_templates.flydsl.kernels import (
        GEMM_DTYPE_BF16,
        GEMM_DTYPE_FP16,
    )

    plan = analyze_epilogue(body_gemm_op, subgraph, args, allow_pointwise=True)
    rejection = _flydsl_rejection(plan)
    if rejection is not None:
        raise _reject(rejection)
    # The kernel adds the bias to the fp32 accumulator, as addmm does.
    bias_input = plan.bias_input if plan.bias is not None else None
    plan.bias = None
    epilogue = plan.epilogue(
        [
            _Output(out.node, out.domain, layout=out.layout, lanes=out.lanes)
            for out in plan.outputs
        ]
    )
    for out in epilogue.outputs:
        _choose_domain(epilogue, out, use_tile=True)

    configs = _flydsl_configs(plan, autotune)
    sources: dict[int, tuple[str, tuple[tuple[int, int | None, bool], ...]]] = {}
    aux_targets = plan.allocate_aux_outputs()
    for index, (_, target) in enumerate(aux_targets, start=1):
        epilogue.outputs[index].target = target
    # Inductor indexes a view capture relative to the buffer it views.
    epilogue_inputs = [
        *(V.graph.get_buffer(capture.get_name()) for capture in plan.captures),
        *(target for _, target in aux_targets),
    ]
    out_dtype_id = (
        GEMM_DTYPE_FP16 if plan.acc_dtype == torch.float16 else GEMM_DTYPE_BF16
    )
    choices: list[Any] = []
    input_nodes = [*plan.main_inputs, *epilogue_inputs]
    for kwargs in configs:
        vec = _vec_size(plan, kwargs)
        if vec is None or not _fits_groups(vec, epilogue.grouping.group, kwargs):
            continue
        if vec not in sources:
            tile_args: OrderedSet[int] = OrderedSet()
            gen = _FlyEpilogueGen(plan, epilogue, vec, epilogue_inputs, tile_args)
            gen.code.fast_math = fast_math
            source = gen.generate()
            # (viewed tensor, flat extent or None for the tensor itself, as
            # int32 words) per epilogue arg; the main output follows the inputs.
            layouts = [node.get_layout() for node in epilogue_inputs]
            layouts.append(plan.main_layout)
            epilogue_args = [
                (i, None if i in tile_args else _storage_extent(layout), False)
                for i, layout in enumerate(layouts)
            ]
            epilogue_args += [
                (i, _storage_extent(layouts[i]), True) for i in gen.code.word_args
            ]
            sources[vec] = (source, tuple(epilogue_args))
        source, epilogue_args = sources[vec]
        tag = hashlib.sha256((source + _vendored_kernel_hash()).encode()).hexdigest()[
            :16
        ]
        error = flex_gemm_flydsl_template.maybe_append_choice(
            choices,
            input_nodes=input_nodes,
            layout=plan.main_layout,
            mutated_inputs=[target for _, target in aux_targets] or None,
            EPILOGUE_SOURCE=source,
            EPILOGUE_TAG=tag,
            NUM_EPILOGUE_ARGS=len(epilogue_args),
            EPILOGUE_ARGS=epilogue_args,
            EPILOGUE_BIAS=(
                -1
                if bias_input is None
                else [n.get_name() for n in epilogue_inputs].index(
                    bias_input.get_name()
                )
            ),
            EPILOGUE_ARG_META=tuple(
                (
                    tuple(int(s) for s in node.get_size()),
                    tuple(int(s) for s in node.get_stride()),
                    # The kernel reads and writes bool and one-byte float
                    # tensors as bytes.
                    "uint8"
                    if node.get_dtype() is torch.bool
                    or node.get_dtype() in _BYTE_FLOATS
                    else str(node.get_dtype()).removeprefix("torch."),
                )
                for node in epilogue_inputs
            ),
            OUT_DTYPE_ID=kwargs.pop("OUT_DTYPE_ID", out_dtype_id),
            **kwargs,
        )
        if error is not None:
            log.debug("FlexGEMM FlyDSL config failed: %s", error)
    if not choices:
        raise _reject("no FlyDSL GEMM config fits this GEMM and epilogue")
    input_gen_fns = {
        index: flex_gemm_autotune_view_input
        for index, input_node in enumerate(input_nodes)
        if isinstance(input_node, ir.ReinterpretView)
    }
    with config.patch(max_autotune=True, max_autotune_gemm_backends="FLYDSL"):
        result, _ = autotune_select_algorithm(
            "flex_gemm_flydsl",
            choices,
            input_nodes,
            plan.main_layout,
            input_gen_fns=input_gen_fns or None,
            return_multi_template=False,
        )
    return plan.results(result, aux_targets)


def flydsl_unavailable_reason(args: Sequence[Any]) -> str | None:
    """Why the FlyDSL GEMM cannot run here, if it cannot."""
    from ...codegen.flydsl import flydsl_utils
    from ...codegen.flydsl.flydsl_scheduling import _get_flydsl_device_arch

    if not torch.version.hip:
        return "FlyDSL needs ROCm"
    if not flydsl_utils.runtime_available():
        return "the FlyDSL runtime is unavailable"
    devices = [
        arg.get_device()
        for arg in args
        if isinstance(arg, ir.IRNode) and arg.get_device() is not None
    ]
    if not devices or devices[0].type != "cuda":
        return "FlyDSL runs on GPU tensors only"
    index = devices[0].index if devices[0].index is not None else 0
    if _get_flydsl_device_arch(index) != "gfx950":
        return "the FlyDSL GEMM targets gfx950"
    if getattr(V.graph, "cpp_wrapper", False) or getattr(V.graph, "aot_mode", False):
        return "FlyDSL does not support AOT wrappers"
    return None


def lower_flydsl_flex_gemm(
    body_gemm_op: Any,
    subgraph: Any,
    args: Sequence[Any],
    *,
    autotune: bool,
    fast_math: bool = False,
) -> Any:
    """Lower a FLYDSL FlexGEMM with its epilogue fused.

    Returns the lowered outputs, or a string saying why it cannot be fused;
    nothing is added to the graph in that case.
    """
    try:
        return _lower(
            body_gemm_op, subgraph, args, autotune=autotune, fast_math=fast_math
        )
    except FlexGemmEpilogueUnsupported as e:
        return str(e)
