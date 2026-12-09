"""Fuse FlexGEMM epilogues with tile-local grouped reductions into a Triton GEMM.

Inductor's template epilogue fusion only handles pointwise consumers of the
GEMM tile. FlexGEMM epilogues may also reduce fixed-size groups of the tile,
for example ``acc.view(m, -1, G).amax(-1)`` for MX scales or a grouped RMSNorm
whose reduction feeds the main output. A group of G columns (or rows) never
crosses a tile when the tile is a multiple of G, so the whole epilogue can run
on the accumulator in registers.

The epilogue body is lowered on its own with the GEMM result replaced by an
input placeholder. Its reductions and the intermediates they produce stay local
to that lowering, and the generated Triton code evaluates each of them on one
of two tile domains: the grouped tile ``[BLOCK_M, BLOCK_N // G, G]`` (or
``[BLOCK_M // G, G, BLOCK_N]`` for row groups) and the reduced tile with the
group lanes removed. Every load the epilogue performs is checked against those
domains before any kernel is built; anything else makes the lowering fall back
to the unfused path.
"""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import logging
from typing import Any, TYPE_CHECKING

import sympy

import torch
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv, Identity, Mod, ModularIndexing

from ... import config, ir
from ...codegen.triton import (
    get_triton_reduction_function,
    triton_compute_type,
    triton_store_type,
    triton_type,
)
from ...dependencies import StarDep
from ...exc import SubgraphLoweringException
from ...ir import TensorBox
from ...ops_handler import DefaultHandler
from ...select_algorithm import (
    autotune_select_algorithm,
    TritonTemplate,
    TritonTemplateKernel,
)
from ...subgraph_lowering import PointwiseSubgraphLowering
from ...utils import sympy_index_symbol
from ...virtualized import OpsValue, V, WrapperHandler
from ..mm_common import load_kernel_template, mm_grid


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence


log = logging.getLogger(__name__)

GROUPED_REDUCTION_TYPES = OrderedSet(["sum", "prod", "max", "min", "any"])
# Largest group a tile can hold; tl.arange also needs a power of two.
MAX_GROUP = 256
MAX_EXPANSION_LANES = (2, 4)


class FlexGemmEpilogueUnsupported(Exception):
    pass


def _reject(reason: str) -> FlexGemmEpilogueUnsupported:
    return FlexGemmEpilogueUnsupported(reason)


def has_reduction(graph_module: torch.fx.GraphModule) -> bool:
    return any(
        isinstance(node.target, torch._ops.OpOverload)
        and torch.Tag.reduction in node.target.tags
        for node in graph_module.graph.nodes
        if node.op == "call_function"
    )


def needs_grouped_epilogue(
    body_gemm_op: Any, graph_module: torch.fx.GraphModule
) -> bool:
    """Whether the epilogue reduces or reshapes the tile, which template
    epilogue fusion cannot express."""
    if has_reduction(graph_module):
        return True
    gemms = graph_module.graph.find_nodes(op="call_function", target=body_gemm_op)
    outputs = graph_module.graph.find_nodes(op="output")[0].args[0]
    main = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
    if len(gemms) != 1 or not isinstance(main, torch.fx.Node):
        return False
    gemm_val, main_val = gemms[0].meta.get("val"), main.meta.get("val")
    if gemm_val is None or main_val is None:
        return False
    return main_val.shape != gemm_val.shape


class _EpilogueLowering(PointwiseSubgraphLowering):
    """Lower the epilogue body, keeping realized intermediates local.

    Reductions always realize, which plain pointwise subgraph lowering
    forbids. Here they become buffers that only this epilogue can see.
    """

    def __init__(
        self, gm: torch.fx.GraphModule, prefix: str, acc: ir.InputBuffer
    ) -> None:
        super().__init__(gm, root_graph_lowering=V.graph)
        self.prefix = prefix
        self.acc = acc
        self.local_buffers: dict[str, ir.Buffer] = {}

    def run_node(self, n: torch.fx.Node) -> Any:
        # Lowerings such as cat read the metadata of the node being lowered.
        self.current_node = n
        return super().run_node(n)

    def register_buffer(self, buffer: ir.Buffer, *, set_name: bool = False) -> str:
        name = f"{self.prefix}_buf{len(self.local_buffers)}"
        if set_name:
            buffer.name = name
        self.local_buffers[name] = buffer
        self.buffers.append(buffer)
        return name

    def register_operation(self, op: ir.Operation) -> str:
        name = f"{self.prefix}_op{len(self.local_buffers)}"
        op.operation_name = name
        return name

    def get_buffer(self, name: str) -> Any:
        if name == self.acc.get_name():
            return self.acc
        if name in self.local_buffers:
            return self.local_buffers[name]
        return self.root_graph.get_buffer(name)

    def try_get_buffer(self, name: str) -> Any:
        if name == self.acc.get_name():
            return self.acc
        if name in self.local_buffers:
            return self.local_buffers[name]
        return self.root_graph.try_get_buffer(name)

    def get_dtype(self, name: str) -> torch.dtype:
        if name == self.acc.get_name():
            return self.acc.get_dtype()
        if name in self.local_buffers:
            return self.local_buffers[name].get_dtype()
        return self.root_graph.get_dtype(name)


def _linear_bounds(
    expr: sympy.Expr, ranges: dict[sympy.Symbol, sympy.Expr]
) -> tuple[sympy.Expr, sympy.Expr] | None:
    """Inclusive bounds of ``expr`` over coordinates in [0, size), when it is
    linear in them with coefficients of known sign. Works for symbolic sizes."""
    sizevars = V.graph.sizevars
    expr = sympy.expand(expr)
    coords = [symbol for symbol in ranges if symbol in expr.free_symbols]
    coeffs = {symbol: expr.coeff(symbol) for symbol in coords}
    rest = sympy.expand(expr - sum(c * symbol for symbol, c in coeffs.items()))
    if rest.free_symbols & ranges.keys() or any(
        c.free_symbols & ranges.keys() for c in coeffs.values()
    ):
        return None
    lower = upper = rest
    for symbol, coeff in coeffs.items():
        span = coeff * (ranges[symbol] - 1)
        if sizevars.statically_known_geq(coeff, 0):
            upper += span
        elif sizevars.statically_known_leq(coeff, 0):
            lower += span
        else:
            return None
    return sympy.expand(lower), sympy.expand(upper)


def _drop_wrapping_mods(
    index: sympy.Expr, ranges: dict[sympy.Symbol, sympy.Expr]
) -> sympy.Expr:
    """Rewrite ModularIndexing that never wraps on the tile as FloorDiv.

    Views such as stack(...).view() index with them; range-based
    simplification cannot drop them when the sizes are symbolic.
    """
    sizevars = V.graph.sizevars

    def rewrite(base: sympy.Expr, divisor: sympy.Expr, modulus: sympy.Expr) -> Any:
        bounds = _linear_bounds(base, ranges)
        if bounds is not None and (
            sizevars.statically_known_geq(bounds[0], 0)
            and sizevars.statically_known_lt(bounds[1], divisor * modulus)
        ):
            return FloorDiv(base, divisor)
        return ModularIndexing(base, divisor, modulus)

    return index.replace(ModularIndexing, rewrite)


@dataclasses.dataclass(frozen=True)
class _Domain:
    """Coordinates of one tile shape the epilogue is evaluated on."""

    name: str
    ranges: dict[sympy.Symbol, sympy.Expr]
    block_shape: tuple[str, ...]
    mask: str
    # (logical sizes, coordinates) for every buffer shape this domain can read.
    patterns: tuple[tuple[tuple[sympy.Expr, ...], tuple[sympy.Expr, ...]], ...]
    # Index comparisons rewrite the grouped coordinate as group * G + lane
    # so that floor division and modulo by G cancel.
    split: dict[sympy.Symbol, sympy.Expr] = dataclasses.field(default_factory=dict)
    split_ranges: dict[sympy.Symbol, sympy.Expr] = dataclasses.field(
        default_factory=dict
    )

    @property
    def block_shape_str(self) -> str:
        return f"[{', '.join(self.block_shape)}]"

    def coords(self, size: Sequence[sympy.Expr]) -> list[sympy.Expr] | None:
        sizevars = V.graph.sizevars
        nonunit = [
            index
            for index, dim in enumerate(size)
            if not sizevars.statically_known_equals(dim, 1)
        ]
        for sizes, coords in self.patterns:
            if len(sizes) == len(nonunit) and all(
                sizevars.statically_known_equals(size[index], expected)
                for index, expected in zip(nonunit, sizes)
            ):
                result = [sympy.S.Zero] * len(size)
                for index, coord in zip(nonunit, coords):
                    result[index] = coord
                return result
        return None

    def simplify(self, index: sympy.Expr) -> sympy.Expr:
        sizevars = V.graph.sizevars
        index = sympy.expand(sizevars.simplify(index.replace(Identity, lambda x: x)))
        index = sizevars.simplify_with_ranges(index, self.ranges)
        return sympy.expand(_drop_wrapping_mods(index, self.ranges))

    def same_index(self, actual: sympy.Expr, expected: sympy.Expr) -> bool:
        if sympy.expand(self.simplify(actual) - self.simplify(expected)) == 0:
            return True
        if not self.split:
            return False
        ranges = {
            **{s: r for s, r in self.ranges.items() if s not in self.split},
            **self.split_ranges,
        }

        def simplify(index: sympy.Expr) -> sympy.Expr:
            index = sympy.expand(index.replace(Identity, lambda arg: arg))
            index = sympy.expand(index.xreplace(self.split))
            return V.graph.sizevars.simplify_with_ranges(index, ranges)

        return sympy.expand(simplify(actual) - simplify(expected)) == 0

    def uses_coords(self, index: sympy.Expr) -> bool:
        return bool(index.free_symbols & self.ranges.keys())

    def within(self, index: sympy.Expr) -> bool:
        """Whether ``index`` uses no tile coordinates of another domain."""
        return all(
            s in self.ranges or not s.name.startswith("epi_")
            for s in index.free_symbols
        )


@dataclasses.dataclass(frozen=True)
class _Grouping:
    """Groups of ``group`` consecutive columns (axis 1) or rows (axis 0)."""

    axis: int
    group: int
    # The [BLOCK_M, BLOCK_N] tile, which reads the accumulator without reshapes.
    tile: _Domain
    full: _Domain
    reduced: _Domain
    # Symbol indexing the lanes within a group in the full domain.
    lane: sympy.Symbol
    prelude: tuple[str, ...]

    @property
    def reduce_dim(self) -> int:
        return 2 if self.axis == 1 else 1

    @property
    def broadcast_suffix(self) -> str:
        return "[:, :, None]" if self.axis == 1 else "[:, None, :]"

    @property
    def domains(self) -> tuple[_Domain, ...]:
        return (self.tile, self.full, self.reduced)


_TILE_PRELUDE = ("epi_tm = idx_m", "epi_tn = idx_n")


def _tile_domain(axis: int, g: sympy.Integer, m: sympy.Expr, n: sympy.Expr) -> _Domain:
    sym = sympy_index_symbol
    tm, tn, tq, tr = sym("epi_tm"), sym("epi_tn"), sym("epi_tq"), sym("epi_tr")
    if axis == 1:
        groups = FloorDiv(n, g)
        group, lane = FloorDiv(tn, g), ModularIndexing(tn, 1, g)
        patterns = (
            ((m, n), (tm, tn)),
            ((m, groups, g), (tm, group, lane)),
            ((m, groups), (tm, group)),
        )
        split = {tn: g * tq + tr}
    else:
        groups = FloorDiv(m, g)
        group, lane = FloorDiv(tm, g), ModularIndexing(tm, 1, g)
        patterns = (
            ((m, n), (tm, tn)),
            ((groups, g, n), (group, lane, tn)),
            ((groups, n), (group, tn)),
        )
        split = {tm: g * tq + tr}
    return _Domain(
        "tile",
        {tm: m, tn: n},
        ("BLOCK_M", "BLOCK_N"),
        "mask",
        patterns,
        split,
        {tq: groups, tr: g},
    )


def _make_grouping(axis: int, group: int, m: sympy.Expr, n: sympy.Expr) -> _Grouping:
    sym = sympy_index_symbol
    g = sympy.Integer(group)
    if axis == 1:
        fm, fg, fr = sym("epi_fm"), sym("epi_fg"), sym("epi_fr")
        rm, rg = sym("epi_rm"), sym("epi_rg")
        groups = FloorDiv(n, g)
        full = _Domain(
            "full",
            {fm: m, fg: groups, fr: g},
            ("BLOCK_M", "BLOCK_N // FLEX_GEMM_GROUP", "FLEX_GEMM_GROUP"),
            "epi_full_mask",
            (
                ((m, n), (fm, g * fg + fr)),
                ((m, groups, g), (fm, fg, fr)),
                ((m, groups), (fm, fg)),
            ),
        )
        reduced = _Domain(
            "reduced",
            {rm: m, rg: groups},
            ("BLOCK_M", "BLOCK_N // FLEX_GEMM_GROUP"),
            "epi_reduced_mask",
            (((m, groups), (rm, rg)),),
        )
        prelude = (
            "epi_rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(INDEX_DTYPE)",
            "epi_groups = pid_n * (BLOCK_N // FLEX_GEMM_GROUP) + "
            "tl.arange(0, BLOCK_N // FLEX_GEMM_GROUP).to(INDEX_DTYPE)",
            "epi_lanes = tl.arange(0, FLEX_GEMM_GROUP).to(INDEX_DTYPE)",
            "epi_fm = epi_rows[:, None, None]",
            "epi_fg = epi_groups[None, :, None]",
            "epi_fr = epi_lanes[None, None, :]",
            "epi_full_mask = (epi_fm < M) & (epi_fg * FLEX_GEMM_GROUP + epi_fr < N)",
            "epi_rm = epi_rows[:, None]",
            "epi_rg = epi_groups[None, :]",
            "epi_reduced_mask = (epi_rm < M) & (epi_rg * FLEX_GEMM_GROUP < N)",
        )
        tile = _tile_domain(axis, g, m, n)
        return _Grouping(axis, group, tile, full, reduced, fr, prelude + _TILE_PRELUDE)

    fq, fr, fn = sym("epi_fq"), sym("epi_fr"), sym("epi_fn")
    rq, rn = sym("epi_rq"), sym("epi_rn")
    groups = FloorDiv(m, g)
    full = _Domain(
        "full",
        {fq: groups, fr: g, fn: n},
        ("BLOCK_M // FLEX_GEMM_GROUP", "FLEX_GEMM_GROUP", "BLOCK_N"),
        "epi_full_mask",
        (
            ((m, n), (g * fq + fr, fn)),
            ((groups, g, n), (fq, fr, fn)),
            ((groups, n), (fq, fn)),
        ),
    )
    reduced = _Domain(
        "reduced",
        {rq: groups, rn: n},
        ("BLOCK_M // FLEX_GEMM_GROUP", "BLOCK_N"),
        "epi_reduced_mask",
        (((groups, n), (rq, rn)),),
    )
    prelude = (
        "epi_groups = pid_m * (BLOCK_M // FLEX_GEMM_GROUP) + "
        "tl.arange(0, BLOCK_M // FLEX_GEMM_GROUP).to(INDEX_DTYPE)",
        "epi_lanes = tl.arange(0, FLEX_GEMM_GROUP).to(INDEX_DTYPE)",
        "epi_cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(INDEX_DTYPE)",
        "epi_fq = epi_groups[:, None, None]",
        "epi_fr = epi_lanes[None, :, None]",
        "epi_fn = epi_cols[None, None, :]",
        "epi_full_mask = (epi_fq * FLEX_GEMM_GROUP + epi_fr < M) & (epi_fn < N)",
        "epi_rq = epi_groups[:, None]",
        "epi_rn = epi_cols[None, :]",
        "epi_reduced_mask = (epi_rq * FLEX_GEMM_GROUP < M) & (epi_rn < N)",
    )
    tile = _tile_domain(axis, g, m, n)
    return _Grouping(axis, group, tile, full, reduced, fr, prelude + _TILE_PRELUDE)


def _nonunit(sizes: Sequence[sympy.Expr]) -> list[sympy.Expr]:
    return [s for s in sizes if not V.graph.sizevars.statically_known_equals(s, 1)]


def _reduction_grouping(
    reduction: ir.Reduction, m: sympy.Expr, n: sympy.Expr
) -> tuple[int, int] | None:
    """(axis, group) of a reduction over groups of the [m, n] tile, if any."""
    sizevars = V.graph.sizevars
    reduction_ranges = _nonunit(reduction.reduction_ranges)
    ranges = _nonunit(reduction.ranges)
    if len(reduction_ranges) != 1 or len(ranges) != 2:
        return None
    group = reduction_ranges[0]
    if not isinstance(group, sympy.Integer):
        return None
    group = int(group)
    if sizevars.statically_known_equals(
        ranges[0], m
    ) and sizevars.statically_known_equals(ranges[1], FloorDiv(n, group)):
        return 1, group
    if sizevars.statically_known_equals(
        ranges[0], FloorDiv(m, group)
    ) and sizevars.statically_known_equals(ranges[1], n):
        return 0, group
    return None


class _NullOps(DefaultHandler):
    """Ops handler for checking an epilogue without generating code."""

    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if name in ("masked", "indirect_indexing", "store", "store_reduction"):
            raise _reject(f"ops.{name} is not supported in grouped epilogues")
        if name in ("reduction", "scan", "sort", "bucketize"):
            raise _reject(f"ops.{name} is not supported in grouped epilogues")
        return "tmp"


@dataclasses.dataclass
class _Output:
    node: ir.IRNode
    domain: str
    # Buffer the value is stored to; None for the main output.
    target: ir.IRNode | None = None
    layout: ir.Layout | None = None
    # An expanded main output stores this many GEMM-shaped lanes along N,
    # interleaved (stack(..., -1).view) or as contiguous chunks (cat).
    lanes: int = 1
    chunked: bool = False


@dataclasses.dataclass(frozen=True)
class _Static:
    """An index value kept symbolic so that masks over it fold.

    Inductor's pointwise cat selects its inputs with masks over the output
    index; per expanded lane those masks are constant.
    """

    value: sympy.Expr | bool
    dtype: torch.dtype


@dataclasses.dataclass(frozen=True)
class _Dead:
    """A masked value whose mask is statically false."""

    other: Any


@dataclasses.dataclass
class _ExternalReads:
    deps: list[StarDep]

    def reads_and_writes(self) -> list[StarDep]:
        return self.deps


class FlexGemmGroupedEpilogue:
    """Everything the template needs to emit a grouped-reduction epilogue.

    Passed to the template as its only subgraph.
    """

    def __init__(
        self,
        grouping: _Grouping,
        acc_name: str,
        acc_dtype: torch.dtype,
        acc_layout: ir.Layout,
        local_buffers: dict[str, ir.Buffer],
        external_names: OrderedSet[str],
        outputs: list[_Output],
        bias: ir.IRNode | None = None,
        alpha: float = 1.0,
        beta: float = 1.0,
        main_inputs: tuple[str, ...] = ("A", "B"),
    ) -> None:
        self.grouping = grouping
        self.acc_name = acc_name
        self.acc_dtype = acc_dtype
        self.acc_layout = acc_layout
        self.local_buffers = local_buffers
        self.external_names = external_names
        self.outputs = outputs
        # addmm terms applied to the fp32 accumulator, as the GEMM would.
        self.bias = bias
        self.alpha = alpha
        self.beta = beta
        # Template names of the mainloop inputs, which precede the captures.
        self.main_inputs = main_inputs

    def get_read_writes(self) -> _ExternalReads:
        return _ExternalReads([StarDep(name) for name in self.external_names])

    def domain(self, name: str) -> _Domain:
        return next(d for d in self.grouping.domains if d.name == name)


class _EpilogueOps(WrapperHandler):
    """Evaluate epilogue IR on the grouped tile domains.

    With ``kernel=None`` this only checks that every load maps onto a domain;
    otherwise it emits Triton code into the kernel's compute buffer.
    """

    def __init__(
        self,
        parent: Any,
        epilogue: FlexGemmGroupedEpilogue,
        kernel: TritonTemplateKernel | None = None,
        acc: str | None = None,
    ) -> None:
        super().__init__(parent)
        self.epilogue = epilogue
        self.kernel = kernel
        self.acc = acc
        self.current = epilogue.grouping.full
        self.reduced_values: dict[str, Any] = {}
        self.upcast = config.triton.codegen_upcast_to_fp32

    @contextlib.contextmanager
    def in_domain(self, domain: _Domain) -> Iterator[None]:
        previous, self.current = self.current, domain
        try:
            yield
        finally:
            self.current = previous

    def emit(self, line: str, dtype: torch.dtype, shape: Sequence[str] | None) -> Any:
        if self.kernel is None:
            return "tmp"
        return self.kernel.cse.generate(
            self.kernel.compute, line, dtype=dtype, shape=tuple(shape or ())
        )

    def compute_dtype(self, dtype: torch.dtype) -> torch.dtype:
        if self.upcast and dtype in (torch.float16, torch.bfloat16):
            return torch.float32
        return dtype

    def round_to(self, value: Any, dtype: torch.dtype, shape: Sequence[str]) -> Any:
        """Round to a buffer's dtype as a store and reload would."""
        value = self.materialize(value)
        compute = self.compute_dtype(dtype)
        if compute is dtype:
            return value
        return self.emit(
            f"{value}.to({triton_type(dtype)}).to({triton_type(compute)})",
            compute,
            shape,
        )

    def evaluate(self, node: ir.IRNode, domain: _Domain) -> Any:
        coords = domain.coords(node.get_size())
        if coords is None:
            raise _reject(
                f"output of shape {list(node.get_size())} does not map onto the "
                f"{domain.name} grouped tile"
            )
        with self.in_domain(domain):
            return node.make_loader()(coords)

    def load(self, name: str, index: sympy.Expr) -> Any:
        domain = self.current
        epilogue = self.epilogue
        if name == epilogue.acc_name:
            return self.load_acc(index)
        if name in epilogue.local_buffers:
            return self.load_local(epilogue.local_buffers[name], index)
        if name not in epilogue.external_names:
            raise _reject(f"epilogue reads {name}, which is not an epilogue input")
        index = domain.simplify(index)
        if not domain.within(index):
            raise _reject(f"capture {name} is indexed outside the {domain.name} tile")
        dtype = V.graph.get_dtype(name)
        if self.kernel is None:
            return "tmp"
        var = self.kernel.args.input(name)
        index_str = self.kernel.kexpr(self.kernel.rename_indexing(index))
        if domain.uses_coords(index):
            line = (
                f"tl.load({var} + tl.broadcast_to({index_str}, "
                f"{domain.block_shape_str}), {domain.mask}, other=0)"
            )
            shape: Sequence[str] = domain.block_shape
        else:
            line = f"tl.load({var} + ({index_str}))"
            shape = ()
        compute = self.compute_dtype(dtype)
        if compute is not dtype:
            line += f".to({triton_type(compute)})"
        return self.emit(line, compute, shape)

    def load_acc(self, index: sympy.Expr) -> Any:
        epilogue = self.epilogue
        domain = self.current
        grouping = epilogue.grouping
        if domain is grouping.reduced:
            return self.load_acc_lane(index)
        coords = domain.coords(epilogue.acc_layout.size)
        if coords is None or not domain.same_index(
            index, epilogue.acc_layout.make_indexer()(coords)
        ):
            raise _reject(
                "the epilogue reads the GEMM result at an index that is not its "
                f"own tile element: {index}"
            )
        return self.acc_value(coords)

    def load_acc_lane(self, index: sympy.Expr) -> Any:
        """Read one fixed lane of every group, as an output contraction does."""
        epilogue = self.epilogue
        grouping = epilogue.grouping
        reduced = grouping.reduced
        if grouping.axis != 1:
            raise _reject("the GEMM result is read on the reduced tile")
        rm, rg = reduced.ranges
        group_start = epilogue.acc_layout.make_indexer()([rm, rg * grouping.group])
        # _lower guarded that the group size divides N.
        n = epilogue.acc_layout.size[1]
        exact = {FloorDiv(n, grouping.group): n / grouping.group}
        lane = reduced.simplify(sympy.expand((index - group_start).xreplace(exact)))
        if not (isinstance(lane, sympy.Integer) and 0 <= lane < grouping.group):
            raise _reject(
                "the epilogue reads the GEMM result on the reduced tile at an "
                f"index that is not a fixed lane of its group: {index}"
            )
        full = grouping.full
        with self.in_domain(full):
            value = self.acc_value(full.coords(epilogue.acc_layout.size))
        if self.kernel is None:
            return value
        lane, width = int(lane), grouping.group
        compute = self.compute_dtype(epilogue.acc_dtype)
        while width > 1:
            width //= 2
            value = self.emit(
                f"tl.split(tl.reshape({value}, (BLOCK_M, BLOCK_N // FLEX_GEMM_GROUP, "
                f"{width}, 2)))[{lane & 1}]",
                compute,
                ("BLOCK_M", "BLOCK_N // FLEX_GEMM_GROUP", str(width)),
            )
            lane >>= 1
        return self.emit(
            f"tl.reshape({value}, ({', '.join(reduced.block_shape)}))",
            compute,
            reduced.block_shape,
        )

    def acc_value(self, coords: Sequence[sympy.Expr]) -> Any:
        epilogue = self.epilogue
        domain = self.current
        value = self.acc
        if domain is epilogue.grouping.full:
            value = f"tl.reshape({value}, ({', '.join(domain.block_shape)}))"
        if epilogue.alpha != 1:
            value = f"{value} * {float(epilogue.alpha)!r}"
        if epilogue.bias is not None:
            bias = epilogue.bias.make_loader()(coords)
            bias = f"{bias}.to(tl.float32)"
            if epilogue.beta != 1:
                bias = f"{bias} * {float(epilogue.beta)!r}"
            value = f"{value} + {bias}"
        dtype = epilogue.acc_dtype
        compute = self.compute_dtype(dtype)
        # Round to the GEMM output dtype, as the unfused GEMM would store it.
        cast = f".to({triton_type(dtype)})"
        if compute is not dtype:
            cast += f".to({triton_type(compute)})"
        return self.emit(f"({value}){cast}", compute, domain.block_shape)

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
                # Per-group math would run per element there; the grouped
                # tile keeps reduced values at [..., 1] until they combine.
                raise _reject("reductions are read on the grouped tile")
            value = self.reduce(buffer.get_name(), data)
            if domain is grouping.reduced:
                return value
            return self.emit(
                f"{value}{grouping.broadcast_suffix}",
                self.compute_dtype(data.dtype),
                None,
            )
        if isinstance(data, ir.Pointwise):
            value = data.inner_fn(coords)
            return self.round_to(value, data.dtype, domain.block_shape)
        raise _reject(f"intermediate {buffer.get_name()} is not pointwise")

    def reduce(self, name: str, reduction: ir.Reduction) -> Any:
        if name in self.reduced_values:
            return self.reduced_values[name]
        grouping = self.epilogue.grouping
        if reduction.reduction_type not in GROUPED_REDUCTION_TYPES:
            raise _reject(
                f"{reduction.reduction_type} reductions are not supported in "
                "grouped epilogues"
            )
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
        ):
            raise _reject(f"reduction {name} does not reduce one group of the tile")
        # The group lanes may not leak into the reduced coordinates.
        for coord in index:
            if grouping.lane in coord.free_symbols:
                raise _reject(f"reduction {name} does not reduce one group of the tile")
        with self.in_domain(full):
            value = self.materialize(reduction.inner_fn(index, rindex))
        dtype = reduction.dtype
        compute = self.compute_dtype(dtype)
        result = self.emit(
            f"{get_triton_reduction_function(reduction.reduction_type)}("
            f"tl.broadcast_to({value}, {full.block_shape_str}), "
            f"{grouping.reduce_dim}).to({triton_compute_type(compute)})",
            compute,
            grouping.reduced.block_shape,
        )
        result = self.round_to(result, dtype, grouping.reduced.block_shape)
        self.reduced_values[name] = result
        return result

    def index_expr(self, expr: sympy.Expr, dtype: torch.dtype) -> Any:
        domain = self.current
        expr = domain.simplify(expr)
        if not domain.within(expr):
            raise _reject(f"index expression {expr} is outside the {domain.name} tile")
        return _Static(expr, dtype)

    def constant(self, value: Any, dtype: torch.dtype) -> Any:
        if isinstance(value, (bool, int)) and not dtype.is_floating_point:
            return _Static(
                bool(value) if dtype is torch.bool else sympy.Integer(value), dtype
            )
        return self._inner.constant(value, dtype)

    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        args = tuple(self.materialize(arg) for arg in args)
        kwargs = {key: self.materialize(value) for key, value in kwargs.items()}
        return getattr(self._inner, name)(*args, **kwargs)

    def materialize(self, value: Any) -> Any:
        while isinstance(value, OpsValue):
            value = value.value
        if isinstance(value, _Dead):
            return self._inner.constant(
                value.other,
                torch.float32 if isinstance(value.other, float) else torch.int64,
            )
        if not isinstance(value, _Static):
            return value
        if self.kernel is None:
            return "tmp"
        if isinstance(value.value, bool):
            return self.emit(
                f"tl.full([], {int(value.value)}, tl.int1)", torch.bool, ()
            )
        domain = self.current
        expr_str = self.kernel.kexpr(self.kernel.rename_indexing(value.value))
        if domain.uses_coords(value.value):
            return self.emit(
                f"tl.broadcast_to({expr_str}, {domain.block_shape_str})"
                f".to({triton_type(value.dtype)})",
                value.dtype,
                domain.block_shape,
            )
        return self.emit(
            f"tl.full([], {expr_str}, {triton_type(value.dtype)})", value.dtype, ()
        )

    def decide(self, name: str, lhs: sympy.Expr, rhs: sympy.Expr) -> bool | None:
        """Statically evaluate ``lhs <name> rhs`` over the current tile, if possible."""
        from torch.utils._sympy.value_ranges import bound_sympy, ValueRanges

        ranges = self.current.ranges
        diff = self.current.simplify(lhs - rhs)
        bounds = _linear_bounds(diff, ranges)
        if bounds is None and all(
            isinstance(ranges[s], sympy.Integer)
            for s in diff.free_symbols & ranges.keys()
        ):
            value_ranges = bound_sympy(
                diff,
                {
                    s: ValueRanges(0, size - 1)
                    for s, size in ranges.items()
                    if isinstance(size, sympy.Integer)
                },
            )
            bounds = value_ranges.lower, value_ranges.upper
        if bounds is None:
            return None
        lower, upper = bounds
        zero = sympy.And(sympy.Eq(lower, 0), sympy.Eq(upper, 0))
        nonzero = sympy.Or(sympy.Gt(lower, 0), sympy.Lt(upper, 0))
        true, false = {
            "lt": (sympy.Lt(upper, 0), sympy.Ge(lower, 0)),
            "le": (sympy.Le(upper, 0), sympy.Gt(lower, 0)),
            "gt": (sympy.Gt(lower, 0), sympy.Le(upper, 0)),
            "ge": (sympy.Ge(lower, 0), sympy.Lt(upper, 0)),
            "eq": (zero, nonzero),
            "ne": (nonzero, zero),
        }[name]
        known = V.graph.sizevars.statically_known_true
        if known(true):
            return True
        if known(false):
            return False
        return None

    def _compare(self, name: str, a: Any, b: Any) -> Any:
        if (
            isinstance(a, _Static)
            and isinstance(b, _Static)
            and not isinstance(a.value, bool)
            and not isinstance(b.value, bool)
        ):
            decided = self.decide(name, a.value, b.value)
            if decided is not None:
                return _Static(decided, torch.bool)
        return self._default(name, (a, b), {})

    def lt(self, a: Any, b: Any) -> Any:
        return self._compare("lt", a, b)

    def le(self, a: Any, b: Any) -> Any:
        return self._compare("le", a, b)

    def gt(self, a: Any, b: Any) -> Any:
        return self._compare("gt", a, b)

    def ge(self, a: Any, b: Any) -> Any:
        return self._compare("ge", a, b)

    def eq(self, a: Any, b: Any) -> Any:
        return self._compare("eq", a, b)

    def ne(self, a: Any, b: Any) -> Any:
        return self._compare("ne", a, b)

    def _logical(self, name: str, a: Any, b: Any, is_and: bool) -> Any:
        for x, y in ((a, b), (b, a)):
            if isinstance(x, _Static) and isinstance(x.value, bool):
                if x.value is is_and:
                    return y
                return _Static(not is_and, torch.bool)
        return self._default(name, (a, b), {})

    def and_(self, a: Any, b: Any) -> Any:
        return self._logical("and_", a, b, True)

    def logical_and(self, a: Any, b: Any) -> Any:
        return self._logical("logical_and", a, b, True)

    def or_(self, a: Any, b: Any) -> Any:
        return self._logical("or_", a, b, False)

    def logical_or(self, a: Any, b: Any) -> Any:
        return self._logical("logical_or", a, b, False)

    def logical_not(self, a: Any) -> Any:
        if isinstance(a, _Static) and isinstance(a.value, bool):
            return _Static(not a.value, torch.bool)
        return self._default("logical_not", (a,), {})

    def where(self, cond: Any, a: Any, b: Any) -> Any:
        if isinstance(cond, _Static) and isinstance(cond.value, bool):
            return a if cond.value else b
        return self._default("where", (cond, a, b), {})

    def masked(self, mask: Any, body: Any, other: Any) -> Any:
        if isinstance(mask, _Static) and isinstance(mask.value, bool):
            return body() if mask.value else _Dead(other)
        # The body's loads would only be masked by the tile bounds.
        raise _reject("masked loads need a mask that is constant on the tile")

    def indirect_indexing(self, *args: Any, **kwargs: Any) -> Any:
        raise _reject("indirect indexing is not supported in grouped epilogues")

    def store(self, *args: Any, **kwargs: Any) -> Any:
        raise _reject("stores are not supported in grouped epilogues")

    def emit_output(self, output: _Output) -> str | None:
        """Evaluate one output. Returns the store line for aux outputs."""
        domain = self.epilogue.domain(output.domain)
        dtype = output.node.get_dtype()
        if output.lanes > 1:
            return self.emit_expanded(output)
        value = self.materialize(self.evaluate(output.node, domain))
        if output.target is None:
            value = f"tl.broadcast_to({value}, {domain.block_shape_str})"
            shape = domain.block_shape
            if domain is self.epilogue.grouping.full:
                value = f"tl.reshape({value}, (BLOCK_M, BLOCK_N))"
                shape = ("BLOCK_M", "BLOCK_N")
            return self.emit(f"{value}.to({triton_store_type(dtype)})", dtype, shape)
        coords = None if output.layout is None else domain.coords(output.layout.size)
        if coords is None:
            raise AssertionError("aux outputs are planned on a domain they map onto")
        index = domain.simplify(output.layout.make_indexer()(coords))
        if self.kernel is None:
            return None
        var = self.kernel.args.input(output.target.get_name())
        index_str = self.kernel.kexpr(self.kernel.rename_indexing(index))
        shape = domain.block_shape_str
        return (
            f"tl.store({var} + tl.broadcast_to({index_str}, {shape}), "
            f"tl.broadcast_to({value}, {shape}).to({triton_store_type(dtype)}), "
            f"{domain.mask})"
        )

    def emit_expanded(self, output: _Output) -> Any:
        """Evaluate each GEMM-shaped lane of an expanded main output and join them."""
        tile = self.epilogue.grouping.tile
        tm, tn = tile.ranges
        n = self.epilogue.acc_layout.size[1]
        lanes = []
        with self.in_domain(tile):
            loader = output.node.make_loader()
            for lane in range(output.lanes):
                col = tn + lane * n if output.chunked else output.lanes * tn + lane
                value = self.materialize(loader([tm, col]))
                lanes.append(
                    self.emit(
                        f"tl.broadcast_to({value}, {tile.block_shape_str})",
                        self.compute_dtype(output.node.get_dtype()),
                        tile.block_shape,
                    )
                )

        def join(values: list[Any]) -> Any:
            # Flattening join(join(v0, v2), join(v1, v3)) gives v0, v1, v2, v3.
            if len(values) == 1:
                return values[0]
            return self.emit(
                f"tl.join({join(values[0::2])}, {join(values[1::2])})",
                lanes_dtype,
                None,
            )

        lanes_dtype = self.compute_dtype(output.node.get_dtype())
        shape = ("BLOCK_M", "BLOCK_N", str(output.lanes))
        dtype = output.node.get_dtype()
        return self.emit(
            f"tl.reshape({join(lanes)}, ({', '.join(shape)}))"
            f".to({triton_store_type(dtype)})",
            dtype,
            shape,
        )


class FlexGemmEpilogueTemplateKernel(TritonTemplateKernel):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._register_extra_template_env_fns(
            self.flex_gemm_def_kernel,
            self.flex_gemm_epilogue,
            self.flex_gemm_store_output,
        )

    def grouped_epilogue(self) -> FlexGemmGroupedEpilogue:
        epilogue = self.subgraphs[0] if self.subgraphs else None
        if not isinstance(epilogue, FlexGemmGroupedEpilogue):
            raise AssertionError("expected the grouped epilogue as the only subgraph")
        return epilogue

    def flex_gemm_store_output(self, val: str) -> str:
        """store_output for the main output tile, contracted or expanded."""
        epilogue = self.grouped_epilogue()
        main = epilogue.outputs[0]
        if main.domain == "reduced":
            reduced = epilogue.grouping.reduced
            rm, rg = (str(s) for s in reduced.ranges)
            return self.store_output(
                (rm, rg), val, reduced.mask, val_shape=reduced.block_shape
            )
        if main.lanes > 1:
            return self.store_output(
                ("epi_xm", "epi_xn"),
                val,
                "epi_xmask",
                val_shape=("BLOCK_M", "BLOCK_N", str(main.lanes)),
            )
        return self.store_output(
            ("idx_m", "idx_n"), val, "mask", val_shape=("BLOCK_M", "BLOCK_N")
        )

    def flex_gemm_def_kernel(self) -> str:
        """def_kernel naming the epilogue inputs and aux outputs after the
        mainloop inputs."""
        main_inputs = self.grouped_epilogue().main_inputs
        extra = [f"EPI_IN{i}" for i in range(len(self.input_nodes) - len(main_inputs))]
        return self.def_kernel(*main_inputs, *extra)

    def flex_gemm_epilogue(self, acc: str, output: str) -> str:
        """Emit the grouped epilogue, leaving the main output tile in ``output``."""
        epilogue = self.grouped_epilogue()
        with self.create_subgraph_body("flex_gemm_epilogue"):
            for line in epilogue.grouping.prelude:
                self.body.writeline(line)
            main_out = epilogue.outputs[0]
            if main_out.lanes > 1:
                lanes = f"tl.arange(0, {main_out.lanes})[None, None, :]"
                self.body.writelines(
                    [
                        "epi_xm = idx_m[:, :, None]",
                        f"epi_xn = idx_n[:, :, None] + N * {lanes}"
                        if main_out.chunked
                        else f"epi_xn = {main_out.lanes} * idx_n[:, :, None] + {lanes}",
                        "epi_xmask = mask[:, :, None]",
                    ]
                )
            handler = _EpilogueOps(V.ops, epilogue, self, acc)
            main = None
            stores = []
            with V.set_ops_handler(handler):
                for out in epilogue.outputs:
                    result = handler.emit_output(out)
                    if out.target is None:
                        main = result
                    else:
                        stores.append(result)
            self.codegen_body()
            for line in stores:
                self.body.writeline(line)
            if self.meta.get("FLEX_GEMM_REPACK_STORE"):
                # AMD's optimize-epilogue pass stores straight from the MFMA
                # layout with 8-byte writes. This identity repack hides the
                # layout conversion from it, so the tile is stored through
                # LDS with 16-byte writes, which is often faster.
                self.body.writelines(
                    [
                        f"epi_lo, epi_hi = tl.split(tl.reshape({main}, "
                        "(BLOCK_M, BLOCK_N // 2, 2)))",
                        "epi_repacked = tl.reshape(tl.join(epi_lo, epi_hi), "
                        "(BLOCK_M, BLOCK_N))",
                    ]
                )
                main = "epi_repacked"
            self.body.writeline(f"{output} = {main}")
            code = self.body.getvalue()
        self.cse.invalidate(OrderedSet())
        return code


class FlexGemmEpilogueTemplate(TritonTemplate):
    kernel_type = FlexGemmEpilogueTemplateKernel


def _template_source() -> str:
    source = load_kernel_template("triton_mm")
    def_kernel = '{{def_kernel("A", "B")}}'
    if source.count(def_kernel) != 1:
        raise AssertionError("triton_mm template def_kernel call changed")
    source = source.replace(def_kernel, "{{flex_gemm_def_kernel()}}")
    store = (
        '{{store_output(("idx_m", "idx_n"), "acc", "mask", '
        'val_shape=("BLOCK_M", "BLOCK_N"))}}'
    )
    if source.count(store) != 1:
        raise AssertionError("triton_mm template store_output call changed")
    return source.replace(
        store,
        '{{flex_gemm_epilogue("acc", "main_val") | indent_except_first(1)}}\n'
        '    {{flex_gemm_store_output("main_val")}}',
    )


_MX_TEMPLATE_SOURCE = r"""
{{flex_gemm_def_kernel()}}
    M = {{size("A", 0)}}
    N = {{size("B", 1)}}
    K = {{size("A", 1)}} * FLEX_GEMM_MX_PACK
    if M * N == 0:
        return
    stride_am = {{stride("A", 0)}}
    stride_ak = {{stride("A", 1)}}
    stride_bk = {{stride("B", 0)}}
    stride_bn = {{stride("B", 1)}}
    stride_sam = {{stride("SA", 0)}}
    stride_sak = {{stride("SA", 1)}}
    stride_sbn = {{stride("SB", 0)}}
    stride_sbk = {{stride("SB", 1)}}

    pid = tl.program_id(0).to(INDEX_DTYPE)
    grid_m = (M + BLOCK_M - 1) // BLOCK_M
    grid_n = (N + BLOCK_N - 1) // BLOCK_N
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // (group_size)
    tl.assume(pid_m >= 0)
    tl.assume(pid_n >= 0)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(INDEX_DTYPE)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(INDEX_DTYPE)
    offs_a_m = rm % M
    offs_b_n = rn % N
    # Packed operand bytes and e8m0 scales of one BLOCK_K step.
    offs_k = tl.arange(0, BLOCK_K // FLEX_GEMM_MX_PACK).to(INDEX_DTYPE)
    offs_s = tl.arange(0, BLOCK_K // 32).to(INDEX_DTYPE)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_idx in range(0, tl.cdiv(K, BLOCK_K)):
        a_k = k_idx * (BLOCK_K // FLEX_GEMM_MX_PACK) + offs_k
        s_k = k_idx * (BLOCK_K // 32) + offs_s
        a_ptrs = A + offs_a_m[:, None] * stride_am + a_k[None, :] * stride_ak
        b_ptrs = B + a_k[:, None] * stride_bk + offs_b_n[None, :] * stride_bn
        sa_ptrs = SA + offs_a_m[:, None] * stride_sam + s_k[None, :] * stride_sak
        sb_ptrs = SB + offs_b_n[:, None] * stride_sbn + s_k[None, :] * stride_sbk
        {% if EVEN_K %}
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        a_scale = tl.load(sa_ptrs)
        b_scale = tl.load(sb_ptrs)
        {% else %}
        # Zero data past K contributes nothing whatever its scale.
        k_mask = a_k < K // FLEX_GEMM_MX_PACK
        s_mask = s_k < K // 32
        a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)
        a_scale = tl.load(sa_ptrs, mask=s_mask[None, :], other=0)
        b_scale = tl.load(sb_ptrs, mask=s_mask[None, :], other=0)
        {% endif %}
        acc = tl.dot_scaled(
            a, a_scale, FLEX_GEMM_MX_FORMAT, b, b_scale, FLEX_GEMM_MX_FORMAT, acc
        )

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(INDEX_DTYPE)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(INDEX_DTYPE)
    idx_m = rm[:, None]
    idx_n = rn[None, :]
    mask = (idx_m < M) & (idx_n < N)

    {{flex_gemm_epilogue("acc", "main_val") | indent_except_first(1)}}
    {{flex_gemm_store_output("main_val")}}
"""

# MX (BlockWise1x32) scaled_mm with tl.dot_scaled, followed by the epilogue.
flex_gemm_mx_epilogue_template = FlexGemmEpilogueTemplate(
    name="flex_gemm_mx_epilogue",
    grid=mm_grid,
    source=_MX_TEMPLATE_SOURCE,
)

flex_gemm_grouped_epilogue_template = FlexGemmEpilogueTemplate(
    name="flex_gemm_grouped_epilogue",
    grid=mm_grid,
    source=_template_source(),
)

_epilogue_counter = itertools.count()


def _copy_graph_module(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
    graph = torch.fx.Graph()
    output = graph.graph_copy(gm.graph, {})
    graph.output(output)
    return torch.fx.GraphModule(gm, graph)


def _mm_configs(
    mat1: ir.IRNode, mat2: ir.IRNode, grouping: _Grouping, autotune: bool
) -> list[dict[str, Any]]:
    """Inductor's mm configs whose tiles hold whole groups."""
    from ...kernel_inputs import MMKernelInputs
    from ..mm import mm_template

    with config.patch(
        max_autotune=True,
        max_autotune_gemm_backends="TRITON",
        max_autotune_gemm_search_space="EXHAUSTIVE" if autotune else "DEFAULT",
    ):
        ktcs = list(V.choices.get_ktc(MMKernelInputs([mat1, mat2]), mm_template, "mm"))
    block = "BLOCK_N" if grouping.axis == 1 else "BLOCK_M"
    configs = []
    fallback = None
    for ktc in ktcs:
        kwargs = {**ktc.params.to_kwargs(), **ktc.extra_kwargs}
        fallback = fallback or kwargs
        if kwargs[block] % grouping.group == 0:
            configs.append(kwargs)
    if not configs and fallback is not None:
        configs.append({**fallback, block: max(fallback[block], grouping.group)})
    seen = OrderedSet[tuple[Any, ...]]()
    unique = []
    for kwargs in configs:
        key = tuple(sorted((k, repr(v)) for k, v in kwargs.items()))
        if key not in seen:
            seen.add(key)
            unique.append(kwargs)
    return unique


def _main_output(node: ir.IRNode, m: sympy.Expr, n: sympy.Expr) -> _Output:
    """Plan the main output: the GEMM shape, contracted [M, N / G] or expanded."""
    sizevars = V.graph.sizevars
    size = node.get_size()
    if len(size) != 2 or not sizevars.statically_known_equals(size[0], m):
        raise _reject("the main epilogue output must have the GEMM output's rows")
    out_n = size[1]
    if sizevars.statically_known_equals(out_n, n):
        return _Output(node, "tile")
    for lanes in MAX_EXPANSION_LANES:
        if sizevars.statically_known_equals(out_n, lanes * n):
            return _Output(node, "tile", lanes=lanes)
    group = 2
    while group <= MAX_GROUP:
        if sizevars.statically_known_equals(out_n, FloorDiv(n, group)):
            # Holds the group size until the grouping is planned.
            return _Output(node, "reduced", lanes=group)
        group *= 2
    raise _reject(
        f"the main epilogue output of shape {list(size)} is neither the GEMM "
        f"output shape [{m}, {n}], a contraction [{m}, {n} / G] for a power of "
        f"two G up to {MAX_GROUP}, nor an expansion [{m}, k * {n}] for k in "
        f"{MAX_EXPANSION_LANES}"
    )


def _choose_domain(
    epilogue: FlexGemmGroupedEpilogue, out: _Output, *, use_tile: bool
) -> None:
    """Pick the first domain, in order of preference, that ``out`` maps onto.

    The reduced tile suits compressed outputs. Full-size outputs that read no
    reduction can also use the plain tile, which reads the accumulator without
    reshaping it; whether that beats one shared grouped layout depends on the
    tile config, so autotuning sees both.
    """
    grouping = epilogue.grouping
    tile = (grouping.tile,) if use_tile else ()
    if out.lanes > 1:
        errors = []
        for chunked in (False, True):
            out.chunked = chunked
            checker = _EpilogueOps(_NullOps(), epilogue)
            try:
                with V.set_ops_handler(checker):
                    checker.emit_output(out)
                return
            except FlexGemmEpilogueUnsupported as e:
                errors.append(f"{'chunked' if chunked else 'interleaved'}: {e}")
        raise _reject(
            f"the expanded output's lanes are not GEMM tiles ({'; '.join(errors)})"
        )
    if out.layout is None and out.domain == "reduced":
        # A contracted main output holds one value per group.
        size = out.node.get_size()
        candidates = (grouping.reduced,)
    elif out.layout is None:
        size = out.node.get_size()
        candidates = (*tile, grouping.full)
    else:
        size = out.layout.size
        candidates = (grouping.reduced, *tile, grouping.full)
    error = None
    for domain in candidates:
        if domain.coords(size) is None:
            continue
        out.domain = domain.name
        checker = _EpilogueOps(_NullOps(), epilogue)
        try:
            with V.set_ops_handler(checker):
                checker.emit_output(out)
            return
        except FlexGemmEpilogueUnsupported as e:
            error = e
    raise error or _reject(
        f"output of shape {list(size)} is neither the GEMM output shape nor one "
        "of its grouped shapes"
    )


def lower_triton_grouped_epilogue(
    body_gemm_op: Any,
    subgraph: Any,
    args: Sequence[Any],
    *,
    autotune: bool,
) -> Any:
    """Lower a TRITON FlexGEMM whose epilogue has grouped reductions.

    Returns the lowered outputs, or a string saying why the epilogue cannot be
    fused this way; nothing is added to the graph in that case.
    """
    try:
        return _lower(body_gemm_op, subgraph, args, autotune=autotune)
    except FlexGemmEpilogueUnsupported as e:
        return str(e)


# tl.dot_scaled formats and elements per storage byte of MX operand dtypes.
_MX_FORMATS = {
    torch.float8_e4m3fn: ("e4m3", 1),
    torch.float8_e5m2: ("e5m2", 1),
    torch.float4_e2m1fn_x2: ("e2m1", 2),
}
MX_BLOCK = 32


@dataclasses.dataclass(frozen=True)
class _MxCall:
    """An MX (BlockWise1x32, e8m0 scales) aten._scaled_mm_v2 call."""

    format: str
    pack: int
    # (A, B, SA, SB) body placeholders, in template input order.
    operands: tuple[torch.fx.Node, ...]
    out_dtype: torch.dtype


def mx_scaled_mm_call(gemm: torch.fx.Node) -> _MxCall | None:
    """Resolve an unswizzled MX scaled_mm, which tl.dot_scaled computes."""
    from torch.fx.operator_schemas import normalize_function

    normalized = normalize_function(
        torch.ops.aten._scaled_mm_v2.default,
        gemm.args,
        gemm.kwargs,
        normalize_to_only_use_kwargs=True,
    )
    if normalized is None:
        return None
    call = normalized.kwargs
    blockwise = [torch.nn.functional.ScalingType.BlockWise1x32.value]
    scales = (*call["scale_a"], *call["scale_b"])
    if (
        list(call["recipe_a"]) != blockwise
        or list(call["recipe_b"]) != blockwise
        or any(call["swizzle_a"])
        or any(call["swizzle_b"])
        or len(scales) != 2
        or call["bias"] is not None
        or call["contraction_dim"]
        or call["use_fast_accum"]
    ):
        return None
    vals = [node.meta.get("val") for node in (call["input"], call["mat2"], *scales)]
    if any(val is None for val in vals):
        return None
    a, b, scale_a, scale_b = vals
    if (
        a.dtype is not b.dtype
        or a.dtype not in _MX_FORMATS
        or scale_a.dtype is not torch.float8_e8m0fnu
        or scale_b.dtype is not torch.float8_e8m0fnu
    ):
        return None
    format_name, pack = _MX_FORMATS[a.dtype]
    return _MxCall(
        format_name,
        pack,
        (call["input"], call["mat2"], *scales),
        call["out_dtype"] or torch.bfloat16,
    )


def is_mx_scaled_mm(body_gemm_op: Any, graph_module: torch.fx.GraphModule) -> bool:
    if body_gemm_op is not torch.ops.aten._scaled_mm_v2.default:
        return False
    gemms = graph_module.graph.find_nodes(op="call_function", target=body_gemm_op)
    return len(gemms) == 1 and mx_scaled_mm_call(gemms[0]) is not None


# (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, GROUP_M) per elements per byte, from
# a gfx950 sweep; the first ones are tried without autotuning. Four warps on
# 256x256 tiles beat eight, and MXFP4 wants the deeper BLOCK_K.
_MX_CONFIGS = {
    1: (
        (256, 256, 128, 4, 16),
        (256, 256, 128, 8, 8),
        (128, 128, 128, 4, 8),
        (64, 64, 128, 4, 8),
        (256, 256, 128, 8, 16),
        (256, 128, 128, 8, 8),
        (128, 256, 128, 8, 8),
        (128, 128, 256, 4, 8),
        (128, 64, 128, 4, 8),
        (64, 128, 128, 4, 8),
    ),
    2: (
        (256, 256, 256, 4, 8),
        (256, 256, 128, 8, 8),
        (128, 128, 256, 4, 8),
        (64, 64, 128, 4, 8),
        (256, 256, 256, 4, 16),
        (256, 256, 128, 4, 16),
        (256, 128, 256, 4, 8),
        (128, 256, 256, 4, 8),
        (128, 128, 128, 4, 8),
        (128, 64, 128, 4, 8),
        (64, 128, 128, 4, 8),
    ),
}
_MX_DEFAULT_CONFIGS = 4


def _mx_configs(
    k: sympy.Expr, pack: int, grouping: _Grouping, autotune: bool
) -> list[dict[str, Any]]:
    sizevars = V.graph.sizevars
    configs = []
    for block_m, block_n, block_k, num_warps, group_m in (
        _MX_CONFIGS[pack] if autotune else _MX_CONFIGS[pack][:_MX_DEFAULT_CONFIGS]
    ):
        if (block_n if grouping.axis == 1 else block_m) % grouping.group:
            continue
        kwargs = {
            "BLOCK_M": block_m,
            "BLOCK_N": block_n,
            "BLOCK_K": block_k,
            "GROUP_M": group_m,
            "EVEN_K": sizevars.statically_known_multiple_of(k, block_k),
            "num_stages": 2,
            "num_warps": num_warps,
        }
        if torch.version.hip:
            kwargs["matrix_instr_nonkdim"] = 16
        configs.append(kwargs)
    return configs


def _repack_store_options(main: _Output) -> list[bool]:
    """FLEX_GEMM_REPACK_STORE values to autotune; whether repacking the main
    tile pays off depends on the tile and epilogue."""
    if torch.version.hip and main.lanes == 1 and main.domain != "reduced":
        return [False, True]
    return [False]


@dataclasses.dataclass
class EpiloguePlan:
    """A FlexGEMM epilogue lowered on its own, ready for a fused template."""

    main_inputs: list[ir.IRNode]
    m: sympy.Expr
    n: sympy.Expr
    k: sympy.Expr
    device: torch.device
    acc_name: str
    acc_dtype: torch.dtype
    acc_layout: ir.Layout
    local_buffers: dict[str, ir.Buffer]
    captures: list[ir.IRNode]
    # The addmm bias, also among the captures, and the realized node it reads.
    bias: ir.IRNode | None
    bias_input: ir.IRNode | None
    alpha: float
    beta: float
    mx: _MxCall | None
    # Main output first, then the aux outputs.
    outputs: list[_Output]
    aux_layouts: list[ir.Layout]
    main_layout: ir.Layout
    grouping: _Grouping
    graph_outputs: Any
    # Batches of a bmm or baddbmm, folded into the rows: m is B * M, and the
    # outputs are planned on [B * M, ...] and returned in their output_sizes.
    batch: sympy.Expr | None = None
    output_sizes: list[Sequence[sympy.Expr]] | None = None
    # A varlen-M grouped_mm, whose main inputs end with its offs.
    grouped: bool = False

    def epilogue(self, outputs: list[_Output]) -> FlexGemmGroupedEpilogue:
        return FlexGemmGroupedEpilogue(
            self.grouping,
            self.acc_name,
            self.acc_dtype,
            self.acc_layout,
            self.local_buffers,
            OrderedSet(capture.get_name() for capture in self.captures),
            outputs,
            bias=self.bias,
            alpha=self.alpha,
            beta=self.beta,
            main_inputs=("A", "B") if self.mx is None else ("A", "B", "SA", "SB"),
        )

    def allocate_aux_outputs(self) -> list[tuple[Any, ir.IRNode]]:
        """The aux output buffers the template writes, as (result, target)."""
        from ...lowering import empty_strided

        aux_targets = []
        for layout in self.aux_layouts:
            aux = empty_strided(
                layout.size, layout.stride, dtype=layout.dtype, device=self.device
            )
            aux_targets.append((aux, ir.TemplateBuffer.realize_template_input(aux)))
        return aux_targets

    def results(self, main: Any, aux_targets: list[tuple[Any, ir.IRNode]]) -> Any:
        results = [main, *(aux for aux, _ in aux_targets)]
        if self.output_sizes is not None:
            from ...lowering import view

            results = [
                view(result, list(size))
                for result, size in zip(results, self.output_sizes, strict=True)
            ]
        if isinstance(self.graph_outputs, (list, tuple)):
            return type(self.graph_outputs)(results)
        return results[0]


def analyze_epilogue(
    body_gemm_op: Any,
    subgraph: Any,
    args: Sequence[Any],
    *,
    allow_pointwise: bool = False,
    allow_batched: bool = False,
    allow_grouped: bool = False,
) -> EpiloguePlan:
    """Lower the epilogue on its own and plan its outputs.

    Plain pointwise epilogues are rejected unless ``allow_pointwise``, since
    template epilogue fusion handles those. With ``allow_batched``, bmm and
    baddbmm epilogues are planned on the [B * M, N] GEMM output, their batch
    folded into the rows (see ``_fold_batch``). With ``allow_grouped``,
    grouped_mm epilogues are planned with ``offs`` the last of the main
    inputs: varlen-M on its [M, N] output, varlen-K as a batch of its groups'
    [M, N] outputs. Raises
    FlexGemmEpilogueUnsupported without changing the graph if the epilogue
    cannot be fused.
    """
    from ...lowering import expand
    from ...select_algorithm import realize_inputs

    aten = torch.ops.aten
    batched_ops = (aten.bmm.default, aten.baddbmm.default)
    if body_gemm_op not in (
        aten.mm.default,
        aten.addmm.default,
        aten._scaled_mm_v2.default,
        *(batched_ops if allow_batched else ()),
        *((aten._grouped_mm.default,) if allow_grouped else ()),
    ):
        raise _reject(
            f"grouped epilogues support mm, addmm and MX scaled_mm, not {body_gemm_op}"
        )
    gm = _copy_graph_module(subgraph.graph_module)
    placeholders = gm.graph.find_nodes(op="placeholder")
    placeholder_args = dict(zip(placeholders, args, strict=True))
    gemm_nodes = gm.graph.find_nodes(op="call_function", target=body_gemm_op)
    if len(gemm_nodes) != 1:
        raise _reject("the epilogue body must contain exactly one GEMM")
    gemm = gemm_nodes[0]
    if any(node.op == "get_attr" for node in gm.graph.nodes):
        raise _reject("epilogue constants are not supported")
    bias_node = None
    alpha = beta = 1.0
    mx = None
    if body_gemm_op is aten._scaled_mm_v2.default:
        mx = mx_scaled_mm_call(gemm)
        if mx is None:
            raise _reject("grouped epilogues support only unswizzled MX scaled_mm")
        operands = list(mx.operands)
    elif body_gemm_op in (aten.addmm.default, aten.baddbmm.default):
        bias_node, *operands = gemm.args
        alpha = gemm.kwargs.get("alpha", 1.0)
        beta = gemm.kwargs.get("beta", 1.0)
    elif body_gemm_op is aten._grouped_mm.default:
        operands = _grouped_mm_operands(gemm)
    else:
        operands = list(gemm.args)
    if any(arg not in placeholder_args for arg in (*operands, bias_node) if arg):
        raise _reject("GEMM operands must be FlexGEMM inputs")
    main_inputs = realize_inputs(*(placeholder_args[arg] for arg in operands))
    mat1, mat2 = main_inputs[:2]
    batch = batch_rows = None
    grouped = body_gemm_op is aten._grouped_mm.default
    if body_gemm_op in batched_ops:
        batch, batch_rows, k = mat1.get_size()
        n = mat2.get_size()[2]
        m = batch * batch_rows
    elif grouped and len(mat2.get_size()) == 2:
        batch_rows, k = mat1.get_size()
        n = mat2.get_size()[1]
        batch = main_inputs[2].get_size()[0]
        m = batch * batch_rows
    elif grouped:
        m, k = mat1.get_size()
        n = mat2.get_size()[2]
    else:
        m, k = mat1.get_size()
        _, n = mat2.get_size()
    device = mat1.get_device_or_error()
    sizevars = V.graph.sizevars
    if mx is None:
        acc_dtype = mat1.get_dtype()
    else:
        acc_dtype = mx.out_dtype
        k = k * mx.pack
        scale_cols = FloorDiv(k, MX_BLOCK)
        # Shapes the eager op checks; dynamic sizes need guards to relate them.
        if not (
            sizevars.guard_or_false(sympy.Eq(mat2.get_size()[0] * mx.pack, k))
            and sizevars.guard_or_false(sympy.Eq(Mod(k, MX_BLOCK), 0))
            and all(
                sizevars.guard_or_false(sympy.Eq(scale.get_size()[0], rows))
                and sizevars.guard_or_false(sympy.Eq(scale.get_size()[1], scale_cols))
                for scale, rows in zip(main_inputs[2:], (m, n))
            )
        ):
            raise _reject(
                "MX scaled_mm needs K divisible by 32 and [M, K / 32] and "
                "[N, K / 32] e8m0 scales"
            )

    prefix = f"flex_gemm_epi{next(_epilogue_counter)}"
    acc_name = f"{prefix}_acc"
    acc_layout = ir.FixedLayout(device, acc_dtype, [m, n], [n, 1])
    acc_buffer = ir.InputBuffer(name=acc_name, layout=acc_layout)
    acc = TensorBox.create(acc_buffer)
    with gm.graph.inserting_before(placeholders[0]):
        acc_node = gm.graph.placeholder(acc_name)
    if batch is not None:
        # The batches of bmm and baddbmm, or the groups of a varlen-K grouped_mm.
        bias_node = _unfold_batched_gemm(gm, gemm, acc_node, bias_node, alpha, beta)
        alpha = beta = 1.0
    else:
        gemm.replace_all_uses_with(acc_node)
    gm.graph.erase_node(gemm)
    gm.recompile()

    captures: list[ir.IRNode] = []
    bias = realized_bias = None
    if bias_node is not None and beta != 0:
        realized_bias = ir.TemplateBuffer.realize_template_input(
            placeholder_args[bias_node]
        )
        captures.append(realized_bias)
        bias = expand(TensorBox(realized_bias), [m, n])
    local_args = []
    for node, arg in placeholder_args.items():
        if isinstance(arg, TensorBox) and node.users:
            realized = ir.TemplateBuffer.realize_template_input(arg)
            if all(c.get_name() != realized.get_name() for c in captures):
                captures.append(realized)
            arg = (
                TensorBox.create(realized)
                if isinstance(realized, ir.Buffer)
                else TensorBox(realized)
            )
        local_args.append(arg)

    lowering = _EpilogueLowering(gm, prefix, acc_buffer)
    try:
        with (
            V.set_graph_handler(lowering),
            config.patch(unroll_reductions_threshold=1, split_reductions=False),
        ):
            lowering.run(acc, *local_args)
    except (NotImplementedError, SubgraphLoweringException) as e:
        raise _reject(f"the epilogue cannot be lowered locally: {e}") from e
    except Exception as e:
        from ...exc import LoweringException

        if isinstance(e, LoweringException):
            raise _reject(f"the epilogue cannot be lowered locally: {e}") from e
        raise

    for buffer in lowering.local_buffers.values():
        if not (
            isinstance(buffer, ir.ComputedBuffer)
            and isinstance(buffer.data, (ir.Pointwise, ir.Reduction))
        ):
            raise _reject(f"the epilogue creates a {type(buffer).__name__}")
        buffer.freeze_layout()
        if batch is not None:
            _fold_batch(buffer, batch, batch_rows)
    reductions = [
        buffer.data
        for buffer in lowering.local_buffers.values()
        if isinstance(buffer.data, ir.Reduction)
    ]
    outputs = lowering.graph_outputs
    output_nodes = [*outputs] if isinstance(outputs, (list, tuple)) else [outputs]
    if not all(isinstance(node, TensorBox) for node in output_nodes):
        raise _reject("epilogue outputs must be tensors")
    main = _main_output(output_nodes[0], m, n)
    groupings = OrderedSet(
        _reduction_grouping(reduction, m, n) for reduction in reductions
    )
    if main.domain == "reduced":
        groupings.add((1, main.lanes))
        main.lanes = 1
    if not groupings:
        if main.lanes == 1 and mx is None and not allow_pointwise:
            raise _reject(
                "the epilogue neither reduces groups nor changes the output shape"
            )
        groupings.add((1, 1))
    if len(groupings) != 1 or None in groupings:
        shapes = ", ".join(
            f"{list(r.ranges)} over {list(r.reduction_ranges)}" for r in reductions
        )
        raise _reject(
            "all epilogue reductions and output contractions must use the same "
            f"fixed-size groups of the [{m}, {n}] GEMM rows or columns, got {shapes}"
        )
    ((axis, group),) = groupings
    if group > MAX_GROUP or group & (group - 1):
        raise _reject(f"group size {group} must be a power of two up to {MAX_GROUP}")
    # The epilogue's own view of the GEMM result already requires this.
    if not V.graph.sizevars.guard_or_false(
        sympy.Eq(Mod(n if axis == 1 else m, group), 0)
    ):
        raise _reject("the grouped GEMM dimension must be a multiple of the group size")
    grouping = _make_grouping(axis, group, m, n)

    # The untouched body keeps fake-tensor metadata for every output.
    out_fx = subgraph.graph_module.graph.find_nodes(op="output")[0].args[0]
    out_fx = [*out_fx] if isinstance(out_fx, (list, tuple)) else [out_fx]

    planned = [main]
    aux_layouts = []
    output_sizes = []
    for node, fx_node in zip(output_nodes[1:], out_fx[1:], strict=True):
        meta = fx_node.meta["val"]
        layout = ir.FixedLayout(
            device,
            meta.dtype,
            ir.convert_shape_to_inductor(meta.shape),
            ir.convert_shape_to_inductor(meta.stride()),
        )
        output_sizes.append(layout.size)
        if batch is not None:
            layout = _fold_batch_layout(layout, batch, batch_rows)
        planned.append(_Output(node, "reduced", layout=layout))
        aux_layouts.append(layout)
    main_meta = out_fx[0].meta["val"]
    main_stride = ir.convert_shape_to_inductor(main_meta.stride())
    main_sizes = ir.convert_shape_to_inductor(main_meta.shape)
    if batch is not None:
        main_stride = _fold_batch_layout(
            ir.FixedLayout(device, main_meta.dtype, main_sizes, main_stride),
            batch,
            batch_rows,
        ).stride
    main_layout = ir.FixedLayout(
        device,
        main_meta.dtype,
        list(main.node.get_size()),
        main_stride,
    )
    return EpiloguePlan(
        main_inputs=list(main_inputs),
        m=m,
        n=n,
        k=k,
        device=device,
        acc_name=acc_name,
        acc_dtype=acc_dtype,
        acc_layout=acc_layout,
        local_buffers=lowering.local_buffers,
        captures=captures,
        bias=bias,
        bias_input=realized_bias,
        alpha=alpha,
        beta=beta,
        mx=mx,
        outputs=planned,
        aux_layouts=aux_layouts,
        main_layout=main_layout,
        grouping=grouping,
        graph_outputs=outputs,
        batch=batch,
        output_sizes=[main_sizes, *output_sizes] if batch is not None else None,
        grouped=grouped,
    )


def _grouped_mm_operands(gemm: torch.fx.Node) -> list[Any]:
    """(input, mat2, offs) of a grouped_mm: varlen-M, [M, K] rows in groups
    ending at ``offs``, each multiplied by its [K, N] of [groups, K, N]; or
    varlen-K, [M, K] by [K, N] with K in groups, into [groups, M, N]."""
    from torch.fx.operator_schemas import normalize_function

    normalized = normalize_function(
        torch.ops.aten._grouped_mm.default,
        gemm.args,
        gemm.kwargs,
        normalize_to_only_use_kwargs=True,
    )
    if normalized is None:
        raise _reject("aten._grouped_mm arguments must bind to its schema")
    call = normalized.kwargs
    if (
        call["offs"] is None
        or call["bias"] is not None
        or call["out_dtype"] is not None
    ):
        raise _reject("grouped_mm epilogues need offs and no bias or out_dtype")
    a, b = (call[name].meta["val"] for name in ("input", "mat2"))
    if a.ndim != 2 or b.ndim not in (2, 3):
        raise _reject(
            "grouped_mm epilogues take a [M, K] input and [groups, K, N] or [K, N] mat2"
        )
    return [call["input"], call["mat2"], call["offs"]]


def _unfold_batched_gemm(
    gm: torch.fx.GraphModule,
    gemm: torch.fx.Node,
    acc_node: torch.fx.Node,
    bias_node: torch.fx.Node | None,
    alpha: float,
    beta: float,
) -> None:
    """Replace a bmm or baddbmm with the [B * M, N] GEMM output viewed as
    [B, M, N], baddbmm's terms applied in the epilogue, and fold the batch of
    the epilogue's [B, R, ...] outputs into their rows, as [B * R, ...]. Returns no bias for the kernel."""
    aten = torch.ops.aten
    graph = gm.graph
    batch, rows, cols = gemm.meta["val"].shape
    with graph.inserting_before(gemm):
        shape = graph.materialize_symints([batch, rows, cols])
        value = graph.call_function(aten.view.default, (acc_node, shape))
        if alpha != 1:
            value = graph.call_function(aten.mul.Tensor, (value, alpha))
        if bias_node is not None and beta != 0:
            bias = bias_node
            if beta != 1:
                bias = graph.call_function(aten.mul.Tensor, (bias, beta))
            value = graph.call_function(aten.add.Tensor, (value, bias))
    gemm.replace_all_uses_with(value)
    (out_node,) = graph.find_nodes(op="output")
    outputs = out_node.args[0]
    single = not isinstance(outputs, (list, tuple))
    folded = []
    for output in [outputs] if single else outputs:
        shape = output.meta["val"].shape if "val" in output.meta else None
        if shape is None or len(shape) < 2 or shape[0] != batch:
            raise _reject("batched epilogue outputs must be [B, ...] of 2 or more dims")
        with graph.inserting_before(out_node):
            folded_shape = graph.materialize_symints([batch * shape[1], *shape[2:]])
            folded.append(
                graph.call_function(aten.reshape.default, (output, folded_shape))
            )
    out_node.args = (folded[0] if single else type(outputs)(folded),)
    return None


def _batch_rows(size: sympy.Expr, rows: Any) -> bool:
    """Whether a batch's ``size`` rows are its M GEMM rows or groups of them."""
    sizevars = V.graph.sizevars
    if sizevars.statically_known_equals(size, rows):
        return True
    hint = sizevars.optimization_hint(size)
    group = sizevars.optimization_hint(rows) // hint if hint > 0 else 0
    return group > 1 and sizevars.statically_known_equals(size, FloorDiv(rows, group))


def _fold_batch_layout(layout: ir.Layout, batch: Any, rows: Any) -> ir.FixedLayout:
    """``layout`` of a [B, R, ...] tensor as [B * R, ...], where R is the M
    rows of a batch or groups of them."""
    sizevars = V.graph.sizevars
    size, stride = list(layout.size), list(layout.stride)
    if not (
        len(size) >= 2
        and sizevars.statically_known_equals(size[0], batch)
        and _batch_rows(size[1], rows)
        and (
            sizevars.statically_known_equals(stride[0], size[1] * stride[1])
            or sizevars.statically_known_equals(batch, 1)
        )
    ):
        raise _reject(
            "batched epilogue tensors must be [B, M, ...] with batches of whole rows"
        )
    return ir.FixedLayout(
        layout.device,
        layout.dtype,
        [batch * size[1], *size[2:]],
        stride[1:],
        layout.offset,
    )


def _fold_batch(buffer: ir.ComputedBuffer, batch: Any, rows: Any) -> None:
    """Compute a [B, R, ...] epilogue buffer, R the M rows of a batch or
    groups of them, as [B * R, ...] in place: row r of the folded buffer is row
    r % R of batch r // R. Loads it already made keep their flat indices,
    which the folded layout shares."""
    sizevars = V.graph.sizevars
    data = buffer.data
    ranges = list(data.ranges)
    if len(ranges) < 2 or not (
        sizevars.statically_known_equals(ranges[0], batch)
        and _batch_rows(ranges[1], rows)
    ):
        return
    inner_fn = data.inner_fn
    inner = ranges[1]

    def folded_fn(index: Sequence[sympy.Expr], *rest: Any) -> Any:
        row, *cols = index
        return inner_fn(
            [FloorDiv(row, inner), ModularIndexing(row, 1, inner), *cols], *rest
        )

    buffer.data = dataclasses.replace(
        data, ranges=[batch * inner, *ranges[2:]], inner_fn=folded_fn
    )
    buffer.layout = _fold_batch_layout(buffer.get_layout(), batch, rows)


def _lower(
    body_gemm_op: Any, subgraph: Any, args: Sequence[Any], *, autotune: bool
) -> Any:
    from .lowering import flex_gemm_autotune_view_input

    plan = analyze_epilogue(body_gemm_op, subgraph, args)
    mat1, mat2 = plan.main_inputs[:2]
    grouping, mx, k = plan.grouping, plan.mx, plan.k
    group = grouping.group
    main = plan.outputs[0]
    variants: dict[bool, FlexGemmGroupedEpilogue] = {}
    for use_tile in (False, True):
        epilogue = plan.epilogue([dataclasses.replace(out) for out in plan.outputs])
        for out in epilogue.outputs:
            _choose_domain(epilogue, out, use_tile=use_tile)
        domains = [out.domain for out in epilogue.outputs]
        if not use_tile or domains != [out.domain for out in variants[False].outputs]:
            variants[use_tile] = epilogue
    # Checks are done; from here on the call lowers to the fused template.
    aux_targets = plan.allocate_aux_outputs()
    for index, (_, target) in enumerate(aux_targets, start=1):
        for epilogue in variants.values():
            epilogue.outputs[index].target = target
    layout = plan.main_layout
    aux_nodes = [target for _, target in aux_targets]
    input_nodes = [*plan.main_inputs, *plan.captures, *aux_nodes]
    if mx is None:
        template = flex_gemm_grouped_epilogue_template
        configs = _mm_configs(mat1, mat2, grouping, autotune)
    else:
        template = flex_gemm_mx_epilogue_template
        configs = [
            {
                **kwargs,
                "FLEX_GEMM_MX_FORMAT": repr(mx.format),
                "FLEX_GEMM_MX_PACK": mx.pack,
            }
            for kwargs in _mx_configs(k, mx.pack, grouping, autotune)
        ]
    choices: list[Any] = []
    for kwargs, (use_tile, epilogue), repack in itertools.product(
        configs, variants.items(), _repack_store_options(main)
    ):
        error = template.maybe_append_choice(
            choices,
            input_nodes=input_nodes,
            layout=layout,
            mutated_inputs=aux_nodes or None,
            subgraphs=[epilogue],
            call_sizes=[plan.m, plan.n],
            FLEX_GEMM_GROUP=group,
            FLEX_GEMM_TILE_OUTPUTS=use_tile,
            FLEX_GEMM_REPACK_STORE=repack,
            **kwargs,
        )
        if error is not None:
            log.debug("FlexGEMM grouped epilogue config failed: %s", error)
    if not choices:
        raise AssertionError("no FlexGEMM grouped epilogue config could be generated")
    input_gen_fns = {
        index: flex_gemm_autotune_view_input
        for index, input_node in enumerate(input_nodes)
        if isinstance(input_node, ir.ReinterpretView)
    }
    result, _ = autotune_select_algorithm(
        "flex_gemm_grouped_epilogue",
        choices,
        input_nodes,
        layout,
        input_gen_fns=input_gen_fns or None,
        return_multi_template=False,
    )
    return plan.results(result, aux_targets)
