# mypy: allow-untyped-defs
"""Render lowered flex score_mod subgraphs into FlyDSL template source."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import functools
import hashlib
import importlib.util
import re
import weakref
from typing import Any, TYPE_CHECKING

import sympy
from sympy.printing.precedence import PRECEDENCE

import torch
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import (
    BitwiseFn_bitwise_and,
    BitwiseFn_bitwise_or,
    BitwiseFn_bitwise_xor,
    FloorDiv,
    Max,
    Min,
    Mod,
    ModularIndexing,
    PythonMod,
    ToFloat,
)

from ...ir import ComputedBuffer, InputBuffer
from ...virtualized import V
from ..common import CSE, CSEVariable, IndentedBuffer, PythonPrinter, ValueRanges
from .flydsl_kernel import FlyDSLTemplateKernel
from .flydsl_ops import FlyDSLOps, FlyDSLValue, RUNTIME_ALIAS, RUNTIME_MODULE
from .flydsl_template import FlyDSLTemplate


if TYPE_CHECKING:
    from collections.abc import Sequence

    from ...ir import Buffer


_COORDINATES = ("b", "h", "m", "n")
_SIZE_NAMES = ("size_b", "size_q", "size_kv")


# Mods compute index expressions on FlyDSL values: Python's ``max`` and
# ``min`` cannot compare them, and ``%`` and ``abs`` treat signless results as
# unsigned. Anything sign-sensitive must print as a runtime shim call.
_PRINTABLE = (
    sympy.Symbol,
    sympy.Integer,
    sympy.Add,
    sympy.Mul,
    sympy.Abs,
    BitwiseFn_bitwise_and,
    BitwiseFn_bitwise_or,
    BitwiseFn_bitwise_xor,
    FloorDiv,
    Max,
    Min,
    Mod,
    ModularIndexing,
    PythonMod,
    ToFloat,
)


class FlyDSLCSEVariable(CSEVariable):
    """A FlyDSL value; ``index_expr`` names the coordinate it was loaded from."""

    def __init__(self, name, bounds, dtype=None, shape=None) -> None:
        super().__init__(name, bounds, dtype)
        self.index_expr: sympy.Expr | None = None
        self.shape = shape

    def __repr__(self) -> str:
        return str(self.name)


# Mods compute in 32 bits, so casts to these would silently narrow.
_WIDE_DTYPES = (torch.int64, torch.uint32, torch.uint64, torch.float64)


class FlyDSLModOps(FlyDSLOps):
    """The pointwise ops of flex mods, which compute floats in f32, integers in
    i32 (narrower ones wrap to their range) and booleans in i1."""

    def emit(self, line: str, dtype: torch.dtype) -> Any:
        kernel = getattr(V, "kernel", None)
        if kernel is None or not hasattr(kernel, "cse"):
            return FlyDSLValue(line, dtype)
        return kernel.cse.generate(
            kernel.body, line, dtype=dtype, bounds=ValueRanges.unknown()
        )

    def compute_dtype(self, dtype: torch.dtype) -> torch.dtype:
        if dtype is torch.bool:
            return dtype
        return torch.float32 if dtype.is_floating_point else torch.int32

    def constant(self, value: Any, dtype: torch.dtype) -> Any:
        info = torch.iinfo(torch.int32)
        if (
            not dtype.is_floating_point
            and dtype is not torch.bool
            and not info.min <= int(value) <= info.max
        ):
            raise NotImplementedError(
                f"score_mod int constant {value} does not fit the int32 the mods "
                "compute in"
            )
        return super().constant(value, dtype)

    def _check_width(self, dtype: torch.dtype) -> None:
        if dtype in _WIDE_DTYPES:
            raise NotImplementedError(
                f"FlyDSL flex score_mods compute in 32 bits; got a cast to {dtype}"
            )

    def to_dtype(
        self,
        x: Any,
        dtype: torch.dtype,
        src_dtype: torch.dtype | None = None,
        use_compute_types: bool = True,
    ) -> Any:
        self._check_width(dtype)
        x = super().to_dtype(x, dtype, src_dtype, use_compute_types)
        return self.cast(x, self.compute_dtype(dtype))

    def to_dtype_bitcast(
        self, x: Any, dtype: torch.dtype, src_dtype: torch.dtype
    ) -> Any:
        self._check_width(dtype)
        self._check_width(src_dtype)
        x = super().to_dtype_bitcast(x, dtype, src_dtype)
        return self.cast(x, self.compute_dtype(dtype))

    def index_expr(self, expr: sympy.Expr, dtype: torch.dtype) -> Any:
        rendered = V.kernel.kexpr(V.kernel.rename_indexing(expr))
        if dtype.is_floating_point:
            return self.emit(f"{RUNTIME_ALIAS}.to_f32({rendered})", torch.float32)
        return self.emit(f"{RUNTIME_ALIAS}.to_i32({rendered})", torch.int32)

    def masked(self, mask: Any, body: Any, other: Any) -> Any:
        raise NotImplementedError("masked loads are not supported in FlyDSL flex mods")


class UnprintableExpr(NotImplementedError):
    def __init__(self, function: str, expr: sympy.Expr) -> None:
        super().__init__(function, expr)
        self.function = function

    def __str__(self) -> str:
        return f"FlyDSL mods cannot compute {self.args[0]} in {self.args[1]}"


class FlyDSLPrinter(PythonPrinter):
    def doprint(self, expr, *args, **kwargs):
        for node in sympy.preorder_traversal(expr):
            if not isinstance(node, _PRINTABLE) and not (
                isinstance(node, sympy.Pow) and node.exp.is_Integer and node.exp > 0
            ):
                raise UnprintableExpr(type(node).__name__, expr)
        return super().doprint(expr, *args, **kwargs)

    def _call(self, name: str, *args: sympy.Expr) -> str:
        return f"{RUNTIME_ALIAS}.{name}({', '.join(map(self.doprint, args))})"

    def _print_PythonMod(self, expr: sympy.Expr) -> str:
        return self._call("remainder", *expr.args)

    _print_Mod = _print_PythonMod

    def _print_Abs(self, expr: sympy.Expr) -> str:
        return self._call("abs", *expr.args)

    def _print_BitwiseFn_bitwise_and(self, expr: sympy.Expr) -> str:
        return self._call("bitwise_and", *expr.args)

    def _print_BitwiseFn_bitwise_or(self, expr: sympy.Expr) -> str:
        return self._call("bitwise_or", *expr.args)

    def _print_BitwiseFn_bitwise_xor(self, expr: sympy.Expr) -> str:
        return self._call("bitwise_xor", *expr.args)

    def _print_ModularIndexing(self, expr: sympy.Expr) -> str:
        x, div, mod = expr.args
        return self._call("remainder", FloorDiv(x, div), mod)

    def _print_Max(self, expr: sympy.Expr) -> str:
        return functools.reduce(
            lambda x, y: f"{RUNTIME_ALIAS}.maximum({x}, {y})",
            map(self.doprint, expr.args),
        )

    def _print_Min(self, expr: sympy.Expr) -> str:
        return functools.reduce(
            lambda x, y: f"{RUNTIME_ALIAS}.minimum({x}, {y})",
            map(self.doprint, expr.args),
        )

    def _print_ToFloat(self, expr: sympy.Expr) -> str:
        if len(expr.args) != 1:
            raise AssertionError("ToFloat expects exactly one argument")
        return f"{RUNTIME_ALIAS}.to_f32({self.doprint(expr.args[0])})"

    def _print_FloorDiv(self, expr: sympy.Expr) -> str:
        x, div = (self.parenthesize(arg, PRECEDENCE["Atom"] - 0.5) for arg in expr.args)
        return f"({x} // {div})"


flydsl_pexpr = FlyDSLPrinter().doprint


@functools.cache
def _runtime_source_hash() -> str:
    # FlyDSL's JIT cache does not see the shim the generated mods call into.
    try:
        spec = importlib.util.find_spec(RUNTIME_MODULE)
    except ModuleNotFoundError:
        spec = None
    if spec is None or spec.origin is None:
        return ""
    with open(spec.origin, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


@dataclasses.dataclass
class FlyDSLSubgraphInfo:
    body: IndentedBuffer
    cse: CSE[Any, str] | None = None

    def to_dict(self):
        return {
            field.name: getattr(self, field.name) for field in dataclasses.fields(self)
        }


# Per graph, FlyDSL mods' runtime scalars: [1] int64 device tensors keyed by
# the integer expression they hold and their device.
_RUNTIME_SCALARS: weakref.WeakKeyDictionary[
    Any, dict[tuple[sympy.Expr, torch.device], Any]
] = weakref.WeakKeyDictionary()


def flydsl_runtime_scalars() -> dict[tuple[sympy.Expr, torch.device], Any]:
    """The current graph's runtime scalars of FlyDSL mods."""
    return _RUNTIME_SCALARS.setdefault(V.graph, {})


class FlyDSLFlexTemplateKernel(FlyDSLTemplateKernel):
    """FlyDSL template kernel that inlines lowered score_mod subgraphs."""

    overrides = FlyDSLModOps  # type: ignore[assignment]

    def __init__(
        self,
        kernel_name: str,
        input_nodes: list[Buffer],
        output_node: Buffer,
        subgraphs: Sequence[Any] | None = None,
        aux_buffers: Sequence[Buffer] | None = None,
        runtime_sizes: Sequence[sympy.Expr] = (),
        runtime_aux: bool = False,
    ) -> None:
        super().__init__(
            kernel_name=kernel_name, input_nodes=input_nodes, output_node=output_node
        )
        self.subgraphs = list(subgraphs) if subgraphs is not None else None
        self.aux_buffers = list(aux_buffers or ())
        # (B, Sq, Sk), which the kernel passes to the mods as ``aux.sizes``.
        self.runtime_sizes = tuple(runtime_sizes)
        # Whether the kernel reads symbolic capture extents from their runtime
        # layouts; otherwise they are guarded to their values.
        self.runtime_aux = runtime_aux
        self.subgraph_bodies: dict[str, FlyDSLSubgraphInfo] = {}
        self.body: IndentedBuffer = IndentedBuffer()
        self.cse = CSE(name_prefix="tmp")
        self._aux_slots: dict[tuple[int, tuple[Any, ...]], int] = {}
        self._aux_slot_specs: list[tuple[int, tuple[Any, ...], int | None]] = []
        self._mod_scalars: dict[str, sympy.Expr] = {}

    def create_cse_var(self, *args, **kwargs):
        return FlyDSLCSEVariable(*args, **kwargs)

    def kexpr(self, expr: sympy.Expr) -> str:
        try:
            return flydsl_pexpr(expr)
        except UnprintableExpr as error:
            # Name the graph's symbols, like u0, rather than the kernel's ks0.
            sizes = {str(name): size for size, name in self.args.sizevars.items()}
            original = expr.xreplace(
                {
                    symbol: sizes[symbol.name]
                    for symbol in expr.free_symbols
                    if symbol.name in sizes
                }
            )
            raise UnprintableExpr(error.function, original) from None

    def gen_imports(self) -> str:
        imports = super().gen_imports()
        if not self.subgraph_bodies:
            return imports
        return imports + f"import {RUNTIME_MODULE} as {RUNTIME_ALIAS}\n"

    def template_env(self, **kwargs) -> dict[str, Any]:
        return {
            **super().template_env(**kwargs),
            "modification": self.modification,
            "mod_key": self.mod_key,
            "aux_slots": self.aux_slots,
        }

    def aux_buffer_index(self, name: str) -> int:
        matches = [
            index
            for index, buffer in enumerate(self.aux_buffers)
            if buffer.get_name() == name
        ]
        if len(matches) != 1:
            raise NotImplementedError(
                f"score_mod reads {name}, which is not exactly one captured tensor"
            )
        return matches[0]

    def aux_slot(
        self, name: str, dim_indices: Sequence[sympy.Expr], coord_names: Sequence[str]
    ) -> tuple[int, dict[int, str]]:
        """Return the aux slot for one read and any computed reader arguments.

        A slot reads ``sum(stride_j * coord_j)`` with one stride per coordinate (0
        broadcasts), so a tensor read with two index patterns takes two slots. An axis
        indexed by a computed value takes a reader position no coordinate uses.
        """
        buffer_index = self.aux_buffer_index(name)
        buffer = self.aux_buffers[buffer_index]
        sizes = [self._aux_extent(s) for s in buffer.get_size()]
        strides = [self._aux_extent(s) for s in buffer.get_stride()]
        if len(dim_indices) != len(sizes):
            raise AssertionError(
                f"captured tensor {name} has rank {len(sizes)} but was indexed with "
                f"{len(dim_indices)} coordinates"
            )
        coord_positions = {
            coord: position for position, coord in enumerate(coord_names)
        }
        spec: list[int | tuple[str, int]] = [0, 0, 0, 0]
        claimed: OrderedSet[int] = OrderedSet()
        computed: list[tuple[int, sympy.Expr]] = []
        for axis, index_expr in enumerate(dim_indices):
            expr = self.rename_indexing(index_expr)
            if expr == sympy.Integer(0) or sizes[axis] == 1:
                continue
            stride = strides[axis] if isinstance(strides[axis], int) else ("axis", axis)
            position = (
                coord_positions.get(str(expr))
                if isinstance(expr, sympy.Symbol)
                else None
            )
            if position is None:
                computed.append((axis, expr))
                continue
            if position in claimed:
                raise NotImplementedError(
                    f"captured tensor {name} is indexed on two axes by {expr}; the "
                    "FlyDSL aux reader has one stride per coordinate"
                )
            claimed.add(position)
            spec[position] = stride

        overrides: dict[int, str] = {}
        for axis, expr in computed:
            position = next((p for p in range(4) if p not in claimed), None)
            if position is None:
                raise NotImplementedError(
                    f"captured tensor {name} is indexed by {expr} on axis {axis}, but "
                    "every aux reader position is already taken by a coordinate"
                )
            claimed.add(position)
            spec[position] = (
                strides[axis] if isinstance(strides[axis], int) else ("axis", axis)
            )
            overrides[position] = self.kexpr(expr)

        numel = (
            1 + sum((size - 1) * stride for size, stride in zip(sizes, strides))
            if all(isinstance(value, int) for value in (*sizes, *strides))
            else None
        )
        key = (buffer_index, tuple(spec))
        slot = self._aux_slots.get(key)
        if slot is None:
            slot = len(self._aux_slot_specs)
            self._aux_slots[key] = slot
            self._aux_slot_specs.append((buffer_index, tuple(spec), numel))
        return slot, overrides

    def _aux_extent(self, expr: sympy.Expr) -> int | sympy.Expr:
        expr = V.graph.sizevars.simplify(expr)
        if isinstance(expr, sympy.Integer) or not self.runtime_aux:
            return V.graph.sizevars.guard_int(expr)
        return expr

    def aux_slots(self) -> tuple[tuple[int, tuple[Any, ...], int | None], ...]:
        """``(buffer index, (stride_b, stride_h, stride_q, stride_kv), numel)`` per
        slot. A stride ``("axis", i)`` is the capture's runtime stride along axis
        ``i`` and a None numel its runtime span."""
        return tuple(self._aux_slot_specs)

    def size_bindings(self, body: str, coord_names: Sequence[str]) -> list[str]:
        """Bind the size symbols ``body`` reads. One that depends only on B, Sq,
        Sk, runtime scalar captures and, with ``runtime_aux``, capture sizes is
        computed from ``aux.sizes``, the captures and ``aux.extent``; any other
        is guarded to its value."""
        aux_names = OrderedSet(buffer.get_name() for buffer in self.aux_buffers)
        scalars = {
            symbol: buffer.get_name()
            for (symbol, _), buffer in flydsl_runtime_scalars().items()
            if isinstance(symbol, sympy.Symbol) and buffer.get_name() in aux_names
        }
        sizes = {
            size: sympy.Symbol(name, integer=True)
            for size, name in zip(self.runtime_sizes, _SIZE_NAMES)
            if isinstance(size, sympy.Symbol)
        }
        extents: dict[sympy.Symbol, str] = {}
        if self.runtime_aux:
            for index, buffer in enumerate(self.aux_buffers):
                for axis, size in enumerate(buffer.get_size()):
                    size = V.graph.sizevars.simplify(size)
                    if isinstance(size, sympy.Symbol) and size not in sizes:
                        extents.setdefault(size, f"aux.extent({index}, {axis})")
        names = {
            **sizes,
            **{
                size: sympy.Symbol(f"extent_{position}", integer=True)
                for position, size in enumerate(extents)
            },
            **{
                symbol: sympy.Symbol(f"scalar_{position}", integer=True)
                for position, symbol in enumerate(scalars)
            },
        }
        lines = []
        for arg_name, expr in self._mod_scalars.items():
            if not re.search(rf"\b{arg_name}\b", body):
                continue
            if expr.free_symbols <= names.keys():
                try:
                    value = flydsl_pexpr(expr.subs(names))
                except UnprintableExpr as error:
                    raise UnprintableExpr(error.function, expr) from None
            else:
                value = str(V.graph.sizevars.guard_int(expr))
            lines.append(f"{arg_name} = {value}")
        bindings = [
            f"{names[size]} = {extent}"
            for size, extent in extents.items()
            if any(re.search(rf"\b{names[size]}\b", line) for line in lines)
        ]
        for symbol, name in scalars.items():
            if any(re.search(rf"\b{names[symbol]}\b", line) for line in lines):
                slot, _ = self.aux_slot(name, (sympy.Integer(0),), coord_names)
                bindings.append(
                    f"{names[symbol]} = {RUNTIME_ALIAS}.to_i32("
                    f"aux[{slot}]({', '.join(coord_names)}))"
                )
        if any(name in line for line in lines for name in _SIZE_NAMES):
            bindings.insert(0, f"{', '.join(_SIZE_NAMES)} = aux.sizes")
        return bindings + lines

    def mod_key(self, *extra: Any) -> str:
        """Hash of the rendered mod bodies, the runtime shim and ``extra``."""
        if not self.subgraph_bodies:
            raise AssertionError("mod_key() called before any modification() rendered")
        payload = "\x00".join(
            [
                *(
                    f"{name}\x00{info.body.getvalue()}"
                    for name, info in sorted(self.subgraph_bodies.items())
                ),
                _runtime_source_hash(),
                *(str(e) for e in extra),
            ]
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    @contextlib.contextmanager
    def set_subgraph_body(self, body_name: str):
        old_state = {
            key.name: getattr(self, key.name)
            for key in dataclasses.fields(FlyDSLSubgraphInfo)
        }
        subgraph = self.subgraph_bodies[body_name]
        for key, value in subgraph.to_dict().items():
            if value is None and key == "cse":
                continue
            setattr(self, key, value)
        try:
            yield
        finally:
            self.subgraph_bodies[body_name] = FlyDSLSubgraphInfo(
                **{
                    key.name: getattr(self, key.name)
                    for key in dataclasses.fields(FlyDSLSubgraphInfo)
                }
            )
            for key, value in old_state.items():
                setattr(self, key, value)

    @contextlib.contextmanager
    def create_subgraph_body(self, body_name: str):
        if body_name in self.subgraph_bodies:
            raise AssertionError(f"Subgraph body '{body_name}' already exists")
        self.subgraph_bodies[body_name] = FlyDSLSubgraphInfo(
            body=IndentedBuffer(), cse=self.cse.clone()
        )
        with self.set_subgraph_body(body_name):
            yield

    def modification(
        self, subgraph_number: int, output_name: str, **fixed_inputs: str
    ) -> str:
        """Render a subgraph as FlyDSL statements binding ``output_name``.

        ``fixed_inputs`` maps placeholder names to template variables (``m`` -> ``q_idx``).
        """
        if self.subgraphs is None or not 0 <= subgraph_number < len(self.subgraphs):
            raise AssertionError(f"Invalid subgraph number {subgraph_number}")
        subgraph = self.subgraphs[subgraph_number]
        num = 0
        while f"mod_{subgraph_number}_{num}" in self.subgraph_bodies:
            num += 1
        from ...kernel.flex.flex_flash_attention import (
            patch_fixed_layout_indexer_for_cutedsl,
        )

        with self.create_subgraph_body(f"mod_{subgraph_number}_{num}"):
            handler = ModificationWrapperFlyDSL(self, subgraph_number, fixed_inputs)
            sizevars_before = OrderedSet(self.args.sizevars)
            with (
                V.set_kernel_handler(self),
                V.set_ops_handler(handler),
                # Each capture reaches the kernel as a view that already
                # applies its storage offset.
                patch_fixed_layout_indexer_for_cutedsl(ignore_offset=True),
            ):
                if isinstance(subgraph, list):
                    raise NotImplementedError(
                        "FlyDSL flex mods do not support scatter graphs"
                    )
                if not isinstance(subgraph, ComputedBuffer):
                    raise AssertionError(
                        f"Expected ComputedBuffer, got {type(subgraph)}"
                    )
                if isinstance(subgraph.data, InputBuffer):
                    out = subgraph.data.make_loader()(())
                else:
                    out = subgraph.data.inner_fn(())
            for expr, arg_name in self.args.sizevars.items():
                if expr not in sizevars_before:
                    self._mod_scalars[arg_name] = expr
            if out is None:
                raise AssertionError(f"Expected a result for {output_name}")
            self.body.writeline(f"{output_name} = {out}")
            body = self.body.getvalue()
            self.body = IndentedBuffer()
            self.body.writelines(
                self.size_bindings(body, [fixed_inputs[axis] for axis in _COORDINATES])
            )
            self.body.splice(body)
            return self.body.getvalue()


class ModificationWrapperFlyDSL(V.WrapperHandler):  # type: ignore[name-defined]
    """Resolve subgraph placeholders and captured-tensor reads."""

    def __init__(
        self,
        kernel: FlyDSLFlexTemplateKernel,
        subgraph_number: int,
        fixed_inputs: dict[str, str],
    ):
        super().__init__(FlyDSLModOps())
        self.name = f"FlyDSLPlaceholderSubstitution_{subgraph_number}"
        self.kernel = kernel
        self.fixed_inputs = dict(fixed_inputs)

    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        try:
            return super()._default(name, args, kwargs)
        except NotImplementedError as error:
            if str(error):
                raise
            raise NotImplementedError(
                f"{name} is not supported in FlyDSL flex mods"
            ) from error

    def load(self, name: str, index: sympy.Expr):
        if name in self.fixed_inputs:
            value = self.fixed_inputs[name]
            dtype = torch.int32 if name in _COORDINATES else torch.float32
            result = self.kernel.cse.generate(
                self.kernel.body,
                f"fx.{'Int32' if dtype == torch.int32 else 'Float32'}({value})",
                bounds=ValueRanges.unknown(),
                dtype=dtype,
            )
            if isinstance(result, FlyDSLCSEVariable) and dtype == torch.int32:
                from ...utils import sympy_index_symbol

                result.index_expr = sympy_index_symbol(value)
            return result
        return self._load_captured_tensor(name, index)

    def _load_captured_tensor(self, name: str, index: sympy.Expr):
        from ...kernel.flex.flex_flash_attention import HierarchicalIndex

        missing = [axis for axis in _COORDINATES if axis not in self.fixed_inputs]
        if missing:
            raise AssertionError(f"modification() needs coordinates {missing}")
        buffer = self.kernel.aux_buffers[self.kernel.aux_buffer_index(name)]
        dim_indices = index.args if isinstance(index, HierarchicalIndex) else (index,)
        if not buffer.get_size():
            dim_indices = ()
        coord_names = [self.fixed_inputs[axis] for axis in _COORDINATES]
        slot, overrides = self.kernel.aux_slot(name, dim_indices, coord_names)
        reader_args = list(coord_names)
        for position, expr in overrides.items():
            reader_args[position] = f"{RUNTIME_ALIAS}.to_i32({expr})"
        read = f"aux[{slot}]({', '.join(reader_args)})"
        # Captures read as f32, except int64 ones, which read exactly.
        if buffer.get_dtype() == torch.int64:
            read = f"{RUNTIME_ALIAS}.to_i32({read})"
            dtype = torch.int32
        else:
            dtype = torch.float32
        return self.kernel.cse.generate(
            self.kernel.body, read, dtype=dtype, bounds=ValueRanges.unknown()
        )

    def store(self, name, index, value, mode=None):
        raise NotImplementedError("Stores are not supported in FlyDSL flex mods")

    def indirect_indexing(self, index_var, size, check=True, wrap_neg=True):
        """Like Triton's flex template, out-of-range indices are not asserted;
        reads past a capture's span return zero through its buffer bound."""
        from ...utils import sympy_index_symbol

        if isinstance(index_var, (int, sympy.Integer)):
            if wrap_neg and index_var < 0:
                return V.graph.sizevars.simplify(sympy.Integer(index_var) + size)
            return sympy.Integer(index_var)

        index_expr = getattr(index_var, "index_expr", None)
        if wrap_neg and (
            index_expr is None
            or not V.graph.sizevars.statically_known_geq(index_expr, 0)
        ):
            ops = self._inner
            index = ops.cast(index_var, torch.int32)
            size = self.kernel.rename_indexing(V.graph.sizevars.simplify(size))
            size_var = ops.emit(
                f"{RUNTIME_ALIAS}.to_i32({self.kernel.kexpr(size)})", torch.int32
            )
            wrapped = ops.where(
                ops.lt(index, ops.constant(0, torch.int32)),
                ops.add(index, size_var),
                index,
            )
            return sympy_index_symbol(str(wrapped))
        if index_expr is not None:
            return index_expr
        return sympy_index_symbol(str(self._inner.cast(index_var, torch.int32)))


class _ModOpProbe(ModificationWrapperFlyDSL):
    """Runs a mod's ops on stand-in reads, without a kernel."""

    def __init__(self) -> None:
        V.WrapperHandler.__init__(self, FlyDSLModOps())

    def load(self, name: str, index: sympy.Expr) -> FlyDSLValue:
        if name in _COORDINATES:
            return FlyDSLValue(name, torch.int32)
        try:
            dtype = V.graph.get_dtype(name)
        except (AttributeError, KeyError):
            dtype = None
        if dtype == torch.int64:
            return FlyDSLValue("x", torch.int32)
        return FlyDSLValue("x", torch.float32)

    def index_expr(self, expr: sympy.Expr, dtype: torch.dtype) -> FlyDSLValue:
        return FlyDSLValue("i", torch.int32)

    def indirect_indexing(self, index_var, size, check=True, wrap_neg=True):
        return sympy.Integer(0)


def unsupported_mod_op(subgraph: Any) -> str | None:
    """Why FlyDSL cannot emit an op of the lowered mod ``subgraph``, else None.
    Reads and indexing are not checked."""
    if isinstance(subgraph, list):
        return "FlyDSL flex mods do not support scatter graphs"
    if not isinstance(subgraph, ComputedBuffer) or isinstance(
        subgraph.data, InputBuffer
    ):
        return None
    try:
        with V.set_ops_handler(_ModOpProbe()):
            subgraph.data.inner_fn(())
    except NotImplementedError as error:
        return str(error)
    return None


class FlyDSLFlexTemplate(FlyDSLTemplate):
    """FlyDSL template whose kernel can inline score_mod subgraphs."""

    kernel_type: type[Any] = FlyDSLFlexTemplateKernel

    def generate(self, **kwargs: Any) -> Any:
        # Bind on a copy: the base builds kernels here and in make_kernel_render.
        subgraphs = kwargs.pop("subgraphs", None)
        aux_buffers = kwargs.pop("aux_buffers", None)
        runtime_sizes = kwargs.pop("runtime_sizes", ())
        runtime_aux = kwargs.pop("runtime_aux", False)
        bound = copy.copy(self)
        bound.kernel_type = functools.partial(  # type: ignore[assignment]
            self.kernel_type,
            subgraphs=subgraphs,
            aux_buffers=aux_buffers,
            runtime_sizes=runtime_sizes,
            runtime_aux=runtime_aux,
        )
        return FlyDSLTemplate.generate(bound, **kwargs)
