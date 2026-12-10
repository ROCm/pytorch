"""Fuse FlexGEMM epilogues into the gfx950 FlyDSL GEMM of flykernels.

The kernel, its configs and the device helpers generated epilogues call live in
``flykernels.flex_gemm`` (see ``flydsl_kernels``); this lowering checks the GEMM
there, generates the epilogue and emits a template that runs the kernel through
its interface. The kernel stages each output tile through LDS in the GEMM
output dtype, after which every thread holds vectors of ``VEC`` consecutive
columns of one row (see ``GemmEpilogue`` in the kernel). The epilogue is
generated as
straight-line FlyDSL code for one such vector, evaluated once per lane with the
lane's column fixed. Column groups are whole within a vector or span adjacent
threads, and row groups span threads of one wave, so grouped reductions are
unrolled over their lanes and shuffled across threads, and contracted outputs
hold one value per group. Capture loads that do not depend on the row are issued once per tile,
before the LDS round trip.

The epilogue is analyzed by the same code as the TRITON grouped epilogue: it is
lowered on its own with the GEMM result replaced by an input, and every load is
checked against the tile domains before any kernel is built.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import functools
import hashlib
import itertools
import logging
import math
import re
from typing import Any, TYPE_CHECKING

import sympy

import torch
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv

from ... import config, ir
from ...codegen.common import IndentedBuffer
from ...codegen.flydsl.flydsl_kernel import FlyDSLTemplateKernel
from ...codegen.flydsl.flydsl_template import FlyDSLTemplate
from ...ops_handler import DefaultHandler
from ...select_algorithm import autotune_select_algorithm
from ...utils import flydsl_xcc_count, sympy_index_symbol
from ...virtualized import OpsValue, V
from ..mm_common import load_kernel_template
from . import flydsl_kernels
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


# Dynamic sizes the epilogue being generated reads at runtime: expressions
# of size symbols, by the variable that holds their value (see _FlyCode).
_SIZES: contextvars.ContextVar[dict[str, sympy.Expr]] = contextvars.ContextVar(
    "flydsl_epilogue_sizes"
)
# What each of those variables is set to, from the epilogue tile.
_SIZE_VALUES = {"epi_m": "t.m", "epi_batches": "t.batches"}


def _print_index(index: sympy.Expr) -> str:
    from ...codegen.common import PythonPrinter

    index = sympy.sympify(index)
    for name, size in _SIZES.get({}).items():
        if size.free_symbols:
            index = index.subs(size, sympy.Symbol(name, integer=True, positive=True))
    unknown = [
        symbol for symbol in index.free_symbols if not str(symbol).startswith("epi_")
    ]
    if unknown:
        raise _reject(
            f"the epilogue indexes with sizes {sorted(map(str, unknown))}, which "
            "FlyDSL reads only as the GEMM's rows and batches"
        )
    return PythonPrinter().doprint(index)


# One-byte floats, which the epilogue holds as their bytes and converts with
# the runtime's gfx950 OCP fp8 conversions; e8m0 only reinterprets bytes.
_BYTE_FLOATS = {
    torch.float8_e4m3fn: "e4m3",
    torch.float8_e5m2: "e5m2",
    torch.float8_e8m0fnu: None,
}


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

    def __init__(self, vec: int, group: int, row_group: int = 1) -> None:
        self.vec = vec
        self.group = group
        self.row_group = row_group
        self.load_lines: list[str] = []
        self.body_lines: list[str] = []
        self.loaded: list[str] = []
        self.cache: dict[str, _Var] = {}
        self.counter = itertools.count()
        # Epilogue arguments: (buffer variable, epilogue arg index, tile view).
        self.args: dict[str, tuple[str, int, bool]] = {}
        self.fragments: dict[str, str] = {}
        self.post_lines: list[str] = []
        self.vector_views: dict[str, str] = {}
        # Epilogue args viewed as int32 words, by the arg they view; the views
        # follow the num_args epilogue args.
        self.num_args = 0
        self.word_args: dict[int, int] = {}
        self.fast_math = False
        # Decoded one-byte floats, by variable, and the bytes they decode.
        self.encoded: dict[str, _Var] = {}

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
        self.vector_views[name] = f"{name} = fge.word_vectors({buffer}, {words})"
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
        code.writeline("with fge.fast_math():")
        with code.indent():
            yield

    def render(self) -> str:
        prelude = [f"{name} = {_SIZE_VALUES[name]}" for name in _SIZES.get({})]
        prelude.append("epi_col = t.col")
        if self.group > 1:
            prelude.append(f"epi_cgrp = epi_col // {self.group}")
        else:
            prelude.append("epi_cgrp = epi_col")
        if self.group > self.vec:
            prelude.append(f"epi_crem = epi_col % {self.group}")
        buffers = [
            f"{name} = t.args[{index}]"
            if tile
            else f"{name} = fge.buffer(t.args[{index}])"
            for name, index, tile in self.args.values()
        ]
        code = IndentedBuffer()
        code.writeline("def epilogue_load(t):")
        with code.indent(), self.fast_math_scope(code):
            code.writelines(prelude)
            code.writelines(line for line in buffers if "fge.buffer" in line)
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
                if self.row_group > 1:
                    code.writeline(f"epi_rgrp = epi_row // {self.row_group}")
                    code.writeline(f"epi_rrem = epi_row % {self.row_group}")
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
        if name in flydsl_kernels.epilogue_runtime.OCML_MATH:
            (x,) = args
            x = self.as_float(x)
            if x.dtype not in (torch.float32, torch.float64):
                x = self.to_dtype(x, torch.float32)
            bits = 8 * x.dtype.itemsize
            return self.emit(f"fge.ocml({name!r}, {x}, {bits})", x.dtype)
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
            decoded = self.emit(f"fge.decode_{fmt}({x})", torch.float32)
            return self.to_dtype(decoded, dtype, use_compute_types=use_compute_types)
        fmt = _BYTE_FLOATS[dtype]
        if fmt is None:
            raise _reject(f"{dtype} values can only be reinterpreted")
        x = self.cast(x, torch.float32)
        byte = self.emit(f"fge.encode_{fmt}({x})", dtype)
        if not use_compute_types:
            return byte
        decoded = self.emit(f"fge.decode_{fmt}({byte})", torch.float32)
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
# The thread's row group and row within it, for groups of rows.
_RGRP = sympy_index_symbol("epi_rgrp")
_RREM = sympy_index_symbol("epi_rrem")
_ROW_VARS = re.compile(r"\bepi_r(ow|grp|rem)\b")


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

    @property
    def col_group(self) -> int:
        """Columns per group: 1 when groups are of rows."""
        grouping = self.epilogue.grouping
        return grouping.group if grouping.axis == 1 else 1

    @property
    def row_reduced(self) -> bool:
        """Whether the current domain holds one value per group of rows."""
        grouping = self.epilogue.grouping
        return grouping.axis == 0 and self.current is grouping.reduced

    def lanes(self, domain: Any) -> int:
        grouping = self.epilogue.grouping
        if domain is grouping.reduced:
            return max(self.code.vec // self.col_group, 1)
        return self.code.vec

    @property
    def wide(self) -> bool:
        """Whether a group spans the vectors of several adjacent threads."""
        return self.col_group > self.code.vec

    def lane_subs(self) -> dict[sympy.Symbol, sympy.Expr]:
        grouping = self.epilogue.grouping
        g, lane, domain = grouping.group, self.lane, self.current
        if grouping.axis == 0:
            # A thread's lanes are columns of its row; a group's rows are
            # in the threads row_threads lanes apart.
            if domain is grouping.tile:
                row: tuple[sympy.Expr, ...] = (_ROW,)
            elif domain is grouping.full:
                row = (_RGRP, _RREM)
            else:
                row = (_RGRP,)
            *rows, col = domain.ranges
            return {**dict(zip(rows, row)), col: _CGRP + lane}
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
        # Rows a whole group apart: epi_rgrp * g + epi_rrem is epi_row.
        rem = index.coeff(_RREM)
        if rem != 0 and index.coeff(_RGRP) == rem * self.epilogue.grouping.group:
            index = sympy.expand(
                index + rem * (_ROW - _RREM - self.epilogue.grouping.group * _RGRP)
            )
        return V.graph.sizevars.simplify(index)

    def print_index(self, index: sympy.Expr) -> str:
        return _print_index(self.lane_index(index))

    def lane_mask(self) -> str:
        grouping = self.epilogue.grouping
        m, n = (_print_index(s) for s in self.epilogue.acc_layout.size)
        g = grouping.group
        if self.row_reduced:
            # The group's first row's thread stores what its threads reduced.
            return (
                f"((epi_row < {m}) & (epi_rrem == 0) & (epi_col + {self.lane} < {n}))"
            )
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
        hoist = not _ROW_VARS.search(printed)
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
        return self.code.emit(line, compute, hoist=hoist)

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
            return groups[self.lane // self.col_group]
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
        if grouping.axis == 0:
            # Each lane reduces its column over the group's threads.
            with self.in_domain(full):
                for lane in range(vec):
                    self.lane = lane
                    value = self.materialize(reduction.inner_fn(index, rindex))
                    value = self.fly.cast(value, self.compute_dtype(reduction.dtype))
                    groups.append(
                        self.butterfly(
                            reduction.reduction_type, value, g, stride="t.row_threads"
                        )
                    )
            self.lane = saved
            with self.in_domain(grouping.reduced):
                groups = [self.round_to(v, reduction.dtype, ()) for v in groups]
            self.reduced_values[name] = groups
            return groups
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

    def butterfly(
        self, reduction_type: str, value: _Var, threads: int, stride: str = "1"
    ) -> _Var:
        """Combine a value across a group's ``threads`` threads, ``stride``
        lanes apart, in each of them."""
        fly = self.fly
        shuffled = fly.cast(value, torch.int32) if value.dtype is torch.bool else value
        offset = 1
        while offset < threads:
            other = self.code.emit(
                f"{shuffled}.shuffle_xor({offset} * {stride}, 64)", shuffled.dtype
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
        extent = _print_index(self.output_extent(output))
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
        words_extent = _print_index(
            FloorDiv(self.output_extent(output) * itemsize, 4 * words)
        )
        base = _print_index(pending[0][0])
        m, n = (_print_index(s) for s in self.epilogue.acc_layout.size)
        # All lanes of a thread share its row and, as N % vec == 0, its validity.
        mask = f"((epi_row < {m}) & (epi_col < {n}))"
        if self.row_reduced:
            mask = f"({mask} & (epi_rrem == 0))"
        for group, lanes in groups.items():
            values = ", ".join(stored[i] for i in lanes)
            index = f"({base}) // {chunk}" + (f" + {group}" if group else "")
            self.code.body_lines.append(
                f"fge.store_vector({vbuf}, {mask}.select({index}, "
                f"{words_extent}), [{values}], {fly})"
            )

    def vector_chunks(
        self, indices: list[sympy.Expr], dtype: torch.dtype
    ) -> tuple[int, dict[int, list[int]]] | None:
        """Split lane indices into aligned runs of a vector store, if they are."""
        n = self.epilogue.acc_layout.size[1]
        vec, g = self.code.vec, self.col_group
        if not isinstance(n, sympy.Integer) or n % vec:
            return None
        offsets = []
        for index in indices:
            offset = sympy.expand(index - indices[0])
            if not isinstance(offset, sympy.Integer):
                return None
            offsets.append(int(offset))
        # The thread's column group starts at a multiple of vec // g.
        try:
            poly = sympy.Poly(indices[0], _ROW, _CGRP, _CREM, _RGRP)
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
        rgrp = int(poly.coeff_monomial(_RGRP))
        const = int(poly.coeff_monomial(1))
        itemsize = 1 if dtype is torch.bool else dtype.itemsize
        chunk = 16 // itemsize
        while chunk > 1 and chunk * itemsize >= 4:
            if all(c % chunk == 0 for c in (row, cgrp, crem, rgrp, const)):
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

            names = ("mat1", "mat2"{% if IS_MXFP %}, "scale_a", "scale_b"{% elif IS_GROUPED %}, "offs"{% endif %})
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


def _storage_extent(layout: ir.Layout) -> sympy.Expr:
    """Elements ``layout`` spans from its storage offset 0."""
    extent = 1 + sum(
        (size - 1) * stride for size, stride in zip(layout.size, layout.stride)
    )
    return V.graph.sizevars.simplify(sympy.expand(extent + layout.offset))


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
        grouping = epilogue.grouping
        code = _FlyCode(
            vec,
            grouping.group if grouping.axis == 1 else 1,
            grouping.group if grouping.axis == 0 else 1,
        )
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

    def output_extent(self, output: _Output) -> sympy.Expr:
        return _storage_extent(self.output_layout(output))

    def generate(self) -> str:
        epilogue = self.epilogue
        m, n = epilogue.acc_layout.size
        acc_dtype = epilogue.acc_dtype
        for output in epilogue.outputs:
            layout = self.output_layout(output)
            # Without grouping the reduced lanes are the tile lanes. Tiles
            # are per batch or group, so their aux outputs are stored by row.
            if (
                (
                    output.target is None
                    or (self.plan.batch is None and not self.plan.grouped)
                )
                and output.lanes == 1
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


def _flydsl_rejection(plan: EpiloguePlan) -> str | None:
    """Why the epilogue cannot be fused, for what the kernel's own checks
    (``interface.problem_for``) do not cover."""
    sizevars = V.graph.sizevars
    if plan.alpha != 1:
        return "addmm alpha must be 1"
    if plan.bias is not None and not (
        plan.beta == 1 and isinstance(plan.bias_input, ir.Buffer)
    ):
        return "addmm bias must be a buffer added with beta 1"
    group = plan.grouping.group
    if plan.grouped and plan.batch is None and plan.grouping.axis == 0 and group > 1:
        return "varlen-M grouped_mm epilogues cannot group rows, which span its groups"
    if plan.grouping.axis == 0:
        rows = plan.m if plan.batch is None else plan.main_inputs[0].get_size()[-2]
        if group > flydsl_kernels.plan.WAVE_SIZE:
            return f"row groups must be at most {flydsl_kernels.plan.WAVE_SIZE} rows"
        if not sizevars.guard_or_false(sympy.Eq(sympy.Mod(rows, group), 0)):
            return "the GEMM's rows must be a multiple of the row group"
        group = 1
    max_vec = flydsl_kernels.plan.MAX_STORE_VECTOR
    if group > max_vec and (group & (group - 1) or group > 64 * max_vec):
        return (
            f"groups wider than {max_vec} columns must be a power of two of at "
            f"most {64 * max_vec} columns, got {group}"
        )
    names = [node.get_name() for node in plan.main_inputs]
    if any(capture.get_name() in names for capture in plan.captures):
        return "the epilogue reads a GEMM operand"
    # TODO: support a dynamic N. Column indices, epilogue tensor strides and the
    # vector width and column groups the configs are chosen by are all derived
    # from a static N; they would need N read from the tile, like epi_m, and its
    # divisibility guarded like M's and K's.
    if not isinstance(sizevars.simplify(plan.n), sympy.Integer):
        return "FlyDSL FlexGEMM needs a static N"
    for node in plan.main_inputs:
        if not isinstance(sizevars.simplify(node.get_layout().offset), sympy.Integer):
            return "GEMM operands need static storage offsets"
    # Buffer resources address at most 4 GiB, and epilogue offsets are Int32.
    for nodes, limit, what in (
        (plan.main_inputs, 2**32, "GEMM operands must span less than 4 GiB"),
        (
            [*plan.captures, plan.main_layout],
            2**31,
            "epilogue tensors must span less than 2 GiB",
        ),
    ):
        for node in nodes:
            layout = node if isinstance(node, ir.Layout) else node.get_layout()
            span = _storage_extent(layout) * layout.dtype.itemsize
            if not sizevars.guard_or_false(sympy.Lt(span, limit)):
                return what
    return None


def _dynamic_sizes(plan: EpiloguePlan) -> dict[str, sympy.Expr]:
    """The symbolic sizes epilogues read from the tile, by variable name."""
    sizevars = V.graph.sizevars
    rows = plan.m if plan.batch is None else plan.main_inputs[0].get_size()[-2]
    sizes = {"epi_m": sizevars.simplify(rows)}
    if plan.batch is not None:
        sizes["epi_batches"] = sizevars.simplify(plan.batch)
    return {name: size for name, size in sizes.items() if size.free_symbols}


def _meets_requirements(plan: EpiloguePlan, problem: Any, config: Any) -> bool:
    """Whether ``config`` handles every runtime size the graph admits.

    The divisors depend on the problem alone, so guarding on them specializes
    the graph no more than any choice would; a minimum K is per config, so
    configs needing one run only static K."""
    sizevars = V.graph.sizevars
    requirements = flydsl_kernels.plan.requirements(problem, config)
    k = plan.main_inputs[0].get_size()[-1]
    k = k * (problem.k // sizevars.optimization_hint(k))  # two fp4 per byte
    rows = plan.m if plan.batch is None else plan.main_inputs[0].get_size()[-2]
    conditions = [
        sympy.Eq(sympy.Mod(rows, requirements.m), 0),
        sympy.Eq(sympy.Mod(plan.n, requirements.n), 0),
        sympy.Eq(sympy.Mod(k, requirements.k), 0),
    ]
    return all(
        sizevars.guard_or_false(condition) for condition in conditions
    ) and sizevars.statically_known_geq(k, requirements.k_min)


def _tensor_spec(layout: ir.Layout) -> Any:
    sizevars = V.graph.sizevars
    return flydsl_kernels.interface.TensorSpec(
        tuple(sizevars.optimization_hints(layout.size)),
        tuple(sizevars.optimization_hints(layout.stride)),
        layout.dtype,
        sizevars.optimization_hint(layout.offset),
    )


def _flydsl_problem(plan: EpiloguePlan, bias_input: ir.IRNode | None) -> Any:
    """The kernel's view of the GEMM, which writes the [M, N] output, or
    [B, M, N] batched, in the accumulator dtype the epilogue reads."""
    a, b, *rest = (_tensor_spec(node.get_layout()) for node in plan.main_inputs)
    offs = rest.pop() if plan.grouped else None
    shape = (*a.shape[:-1], b.shape[-1])
    if plan.grouped and plan.batch is not None:
        shape = (offs.shape[0], *shape)
    stride = (shape[1] * shape[2], shape[2], 1) if len(shape) == 3 else (shape[1], 1)
    problem, reason = flydsl_kernels.interface.problem_for(
        a,
        b,
        flydsl_kernels.interface.TensorSpec(shape, stride, plan.acc_dtype),
        scale_a=rest[0] if rest else None,
        scale_b=rest[1] if rest else None,
        bias=None if bias_input is None else _tensor_spec(bias_input.get_layout()),
        offs=offs,
        num_xccs=flydsl_xcc_count(plan.device),
    )
    if problem is None:
        raise _reject(reason)
    return problem


# Configs compiled and benchmarked without max-autotune, best ranked first.
FLYDSL_DEFAULT_CHOICES = 4


def _benchmark_offs(node: ir.IRNode, rows: sympy.Expr) -> torch.Tensor:
    """Evenly spaced group ends of ``rows``, for benchmarking grouped GEMMs."""
    sizevars = V.graph.sizevars
    groups = sizevars.optimization_hint(node.get_size()[0])
    total = sizevars.optimization_hint(rows)
    return torch.linspace(
        0, total, groups + 1, dtype=torch.int32, device=node.get_device_or_error()
    )[1:].contiguous()


def _flydsl_choices(
    plan: EpiloguePlan,
    problem: Any,
    autotune: bool,
    constraints: dict[str, Any] | None,
) -> list[Any]:
    exhaustive = autotune and config.max_autotune_gemm_search_space == "EXHAUSTIVE"
    try:
        choices = flydsl_kernels.plan.choices(
            problem,
            group=plan.grouping.group,
            axis=plan.grouping.axis,
            num_cus=torch.cuda.get_device_properties(plan.device).multi_processor_count,
            exhaustive=exhaustive,
            limit=None,
            constraints=constraints,
        )
    except ValueError as e:
        raise NotImplementedError(f"FlexGEMM FLYDSL config: {e}") from e
    choices = [
        choice
        for choice in choices
        if _meets_requirements(plan, problem, choice.config)
    ]
    if not autotune:
        choices = choices[:FLYDSL_DEFAULT_CHOICES]
    if constraints and not choices:
        raise NotImplementedError(
            "no supported FlyDSL GemmConfig matches "
            f"config_constraints={constraints!r} for this call"
        )
    return choices


def _lower(
    body_gemm_op: Any,
    subgraph: Any,
    args: Sequence[Any],
    *,
    autotune: bool,
    fast_math: bool,
    config_constraints: dict[str, Any] | None,
) -> Any:
    from .lowering import flex_gemm_autotune_view_input

    plan = analyze_epilogue(
        body_gemm_op,
        subgraph,
        args,
        allow_pointwise=True,
        allow_batched=True,
        allow_grouped=True,
    )
    rejection = _flydsl_rejection(plan)
    if rejection is not None:
        raise _reject(rejection)
    # The kernel adds the bias to the fp32 accumulator, as addmm does.
    bias_input = plan.bias_input if plan.bias is not None else None
    problem = _flydsl_problem(plan, bias_input)
    plan.bias = None
    epilogue = plan.epilogue(
        [
            _Output(out.node, out.domain, layout=out.layout, lanes=out.lanes)
            for out in plan.outputs
        ]
    )
    for out in epilogue.outputs:
        _choose_domain(epilogue, out, use_tile=True)

    gemm_choices = _flydsl_choices(plan, problem, autotune, config_constraints)
    sources: dict[int, tuple[str, tuple[tuple[int, bool, bool], ...]]] = {}
    aux_targets = plan.allocate_aux_outputs()
    for index, (_, target) in enumerate(aux_targets, start=1):
        epilogue.outputs[index].target = target
    # Inductor indexes a view capture relative to the buffer it views.
    epilogue_inputs = [
        *(V.graph.get_buffer(capture.get_name()) for capture in plan.captures),
        *(target for _, target in aux_targets),
    ]
    choices: list[Any] = []
    input_nodes = [*plan.main_inputs, *epilogue_inputs]
    for gemm_choice in gemm_choices:
        vec = gemm_choice.vec
        if vec not in sources:
            tile_args: OrderedSet[int] = OrderedSet()
            gen = _FlyEpilogueGen(plan, epilogue, vec, epilogue_inputs, tile_args)
            gen.code.fast_math = fast_math
            token = _SIZES.set(_dynamic_sizes(plan))
            try:
                source = gen.generate()
            finally:
                _SIZES.reset(token)
            # (viewed tensor, flat or the tensor itself, as int32 words) per
            # epilogue arg; the main output follows the inputs.
            epilogue_args = [
                (i, i not in tile_args, False) for i in range(len(epilogue_inputs) + 1)
            ]
            epilogue_args += [(i, True, True) for i in gen.code.word_args]
            sources[vec] = (source, tuple(epilogue_args))
        source, epilogue_args = sources[vec]
        error = flex_gemm_flydsl_template.maybe_append_choice(
            choices,
            input_nodes=input_nodes,
            layout=plan.main_layout,
            mutated_inputs=[target for _, target in aux_targets] or None,
            EPILOGUE_SOURCE=source,
            EPILOGUE_KEY=hashlib.sha256(source.encode()).hexdigest()[:16],
            EPILOGUE_ARGS=epilogue_args,
            EPILOGUE_BIAS=(
                None
                if bias_input is None
                else [n.get_name() for n in epilogue_inputs].index(
                    bias_input.get_name()
                )
            ),
            EPILOGUE_ARG_META=tuple(
                (
                    tuple(V.graph.sizevars.optimization_hints(node.get_size())),
                    tuple(V.graph.sizevars.optimization_hints(node.get_stride())),
                    str(node.get_dtype()).removeprefix("torch."),
                )
                for node in epilogue_inputs
            ),
            PROBLEM=dataclasses.asdict(problem),
            CONFIG=dataclasses.asdict(gemm_choice.config),
            IS_MXFP=problem.is_mx,
            IS_GROUPED=plan.grouped,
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
    if plan.grouped:
        # Groups split the rows, or K of a varlen-K grouped_mm.
        total = plan.m if plan.batch is None else plan.k
        input_gen_fns[2] = functools.partial(_benchmark_offs, rows=total)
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
    from ...codegen.flydsl.flydsl_scheduling import _get_flydsl_device_arch

    if not torch.version.hip:
        return "FlyDSL needs ROCm"
    reason = flydsl_kernels.unavailable_reason()
    if reason is not None:
        return reason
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
    config_constraints: dict[str, Any] | None = None,
) -> Any:
    """Lower a FLYDSL FlexGEMM with its epilogue fused.

    ``config_constraints`` (the ``config`` kernel option) requires
    ``flykernels.flex_gemm.plan.GemmConfig`` fields to take given values.

    Returns the lowered outputs, or a string saying why it cannot be fused;
    nothing is added to the graph in that case.
    """
    try:
        return _lower(
            body_gemm_op,
            subgraph,
            args,
            autotune=autotune,
            fast_math=fast_math,
            config_constraints=config_constraints,
        )
    except FlexGemmEpilogueUnsupported as e:
        return str(e)
