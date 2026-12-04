# mypy: allow-untyped-defs
"""Mask captures, and the FlyDSL mask compiler run against Inductor's sizes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import sympy

import torch
from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols
from torch.utils._ordered_set import OrderedSet

from ...codegen.flydsl.flydsl_flex_kernel import flydsl_runtime_scalars
from ...virtualized import V
from . import flydsl_kernels


if TYPE_CHECKING:
    from torch.fx import Node


def _is_cpu_buffer(buffer) -> bool:
    device = getattr(buffer, "get_device", lambda: None)()
    return device is not None and device.type == "cpu"


def _is_size(buffer) -> bool:
    return isinstance(buffer, (int, sympy.Expr))


def mask_capture_tensors(mask_mod_other_buffers):
    """The captured tensors of a mask_mod, without the sizes passed with them."""
    return [buffer for buffer in mask_mod_other_buffers if not _is_size(buffer)]


def flydsl_runtime_scalar(expr, device: torch.device):
    """A realized [1] int64 device tensor holding the integer ``expr``, made
    once per graph. Mods read it instead of guarding ``expr``, as CuteDSL passes
    Int64 aux_scalars, so a new value, backed or data-dependent, does not
    recompile."""
    from ...lowering import full
    from .common import maybe_realize

    scalars = flydsl_runtime_scalars()
    if (expr, device) not in scalars:
        tensor = full([1], expr, dtype=torch.int64, device=device)
        (scalars[expr, device],) = maybe_realize([tensor])
    return scalars[expr, device]


def is_int_capture(node: Node, buffer) -> bool:
    """Whether ``buffer``, the capture for placeholder ``node``, is an integer
    expression; SymPy cannot tell for some, like a bitwise one."""
    if not isinstance(buffer, sympy.Expr):
        return False
    value = node.meta.get("val")
    if value is None:
        return bool(buffer.is_integer)
    return isinstance(value, (int, torch.SymInt))


def prepare_flydsl_mask_captures(
    mask_mod_other_buffers,
    device: torch.device,
    graph_module=None,
    attention_sizes=(),
):
    """Move 0-d mask captures to ``device`` as [1] tensors; FlyDSL kernel
    arguments need a dim. Integer scalars that ``graph_module`` reads and that
    are not sums or products of B, Sq and Sk, like a decode offset, become [1]
    int64 runtime scalars, so a new value does not recompile."""
    from ...ir import StorageBox, TensorBox
    from ...lowering import to_device, view

    sizes = OrderedSet(
        size for size in attention_sizes if isinstance(size, sympy.Symbol)
    )
    placeholders = (
        [node for node in graph_module.graph.nodes if node.op == "placeholder"][4:]
        if graph_module is not None
        else []
    )
    prepared = []
    for index, buffer in enumerate(mask_mod_other_buffers):
        if (
            index < len(placeholders)
            and placeholders[index].users
            and is_int_capture(placeholders[index], buffer)
            and not flydsl_kernels.mask_compiler.is_size_arithmetic(
                V.graph.sizevars.simplify(buffer), sizes
            )
        ):
            buffer = TensorBox(flydsl_runtime_scalar(buffer, device))
        if isinstance(buffer, StorageBox):
            buffer = TensorBox(buffer)
        if isinstance(buffer, TensorBox) and len(buffer.get_size()) == 0:
            if _is_cpu_buffer(buffer):
                buffer = to_device(buffer, device)
            buffer = view(buffer, [1])
        prepared.append(buffer)
    return prepared


class _InductorSizes:
    """Answers the mask compiler's size questions, guarding as Inductor does."""

    def guard_int(self, expr) -> int:
        return V.graph.sizevars.guard_int(expr)

    def simplify(self, expr):
        return V.graph.sizevars.simplify(expr)

    def holds(self, condition) -> bool:
        return V.graph.sizevars.evaluate_expr(condition)

    def is_backed(self, expr) -> bool:
        return not free_unbacked_symbols(expr)


def lower_flydsl_mask_graph(
    graph_module,
    mask_mod_other_buffers,
    static_extents: bool = False,
    attention_sizes=(),
):
    """``(program, "")`` for a mask_mod graph, or ``(None, reason)``; see
    ``flydsl.kernels.flex_attention.mask_compiler.compile_mask_graph``."""
    compiler = flydsl_kernels.mask_compiler
    captures = []
    for buffer in mask_mod_other_buffers:
        if _is_size(buffer):
            captures.append(buffer)
            continue
        try:
            captures.append(
                compiler.MaskCapture(
                    shape=tuple(buffer.get_size()),
                    stride=tuple(buffer.get_stride()),
                    dtype=buffer.get_dtype(),
                    on_device=not _is_cpu_buffer(buffer),
                )
            )
        except AttributeError:
            return None, "mask_mod requires backed captured-buffer shapes and strides"
    return compiler.compile_mask_graph(
        graph_module,
        captures,
        sizes=_InductorSizes(),
        attention_sizes=attention_sizes,
        static_extents=static_extents,
    )


def add_block_states(program, **kwargs):
    return flydsl_kernels.mask_compiler.add_block_states(program, **kwargs)
