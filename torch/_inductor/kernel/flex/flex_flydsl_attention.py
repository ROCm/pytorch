# mypy: allow-untyped-defs

import dataclasses
import functools
import math
from dataclasses import dataclass
from typing import Any

import sympy

import torch
from torch._inductor.utils import ceildiv
from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols
from torch.nn.attention.flex_attention import _LARGE_SPARSE_BLOCK_SIZE
from torch.utils._ordered_set import OrderedSet

from ... import config
from ...codegen.flydsl.flydsl_flex_kernel import (
    flydsl_runtime_scalars,
    FlyDSLFlexTemplate,
)
from ...ir import (
    Buffer,
    ExternKernel,
    FixedLayout,
    Pointwise,
    ReinterpretView,
    StorageBox,
    TensorBox,
)
from ...lowering import constant_pad_nd, empty_strided, full, lowerings
from ...select_algorithm import autotune_select_algorithm
from ...virtualized import ops, V
from . import flydsl_kernels
from .common import (
    construct_strides,
    create_indices_fake,
    create_num_blocks_fake_generator,
    freeze_irnodes,
    get_fwd_subgraph_outputs,
    infer_dense_strides,
    load_flex_template,
    maybe_realize,
)
from .flex_flash_attention import is_trivial_mask_graph, is_trivial_score_graph
from .flex_flydsl_mask import (
    add_block_states,
    flydsl_runtime_scalar,
    is_int_capture,
    lower_flydsl_mask_graph,
    mask_capture_tensors,
    prepare_flydsl_mask_captures,
)


aten = torch.ops.aten

flex_flydsl_forward_template = FlyDSLFlexTemplate(
    name="flex_flydsl_forward",
    source=load_flex_template("flydsl_forward"),
)
# The same kernel, named for autotuning.
flex_flydsl_dualwave_forward_template = FlyDSLFlexTemplate(
    name="flex_flydsl_forward_dualwave",
    source=load_flex_template("flydsl_forward"),
)

_MAX_BUFFER_BYTES = 1 << 32
perf_hint_log = torch._logging.getArtifactLogger(__name__, "perf_hints")
_FLYDSL_DTYPES = {torch.bfloat16: "bf16", torch.float16: "fp16"}
_SCORE_MOD_CAPTURE_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def _contiguous_strides(shape):
    """Row-major strides of ``shape`` as ints, or SymInts for symbolic sizes."""
    return construct_strides(shape, range(len(shape) - 1, -1, -1))


def _sym(expr):
    """``expr`` as an int, or as a SymInt whose comparisons add shape guards."""
    if isinstance(expr, (int, sympy.Integer)):
        return int(expr)
    expr = V.graph.sizevars.simplify(expr)
    if isinstance(expr, sympy.Integer):
        return int(expr)
    if free_unbacked_symbols(expr):
        raise ValueError(f"FlyDSL flex attention needs backed sizes, got {expr}")
    return V.graph.sizevars.shape_env.create_symintnode(expr, hint=None)


def _syms(values):
    return tuple(_sym(value) for value in values)


def _static_scale(scale, query, key) -> tuple[float | None, str]:
    """``scale`` as a float. A symbolic scale is specialized unless it reads a
    batch, head or sequence size of ``query`` or ``key``, which the kernels keep
    at runtime; the head dims are specialized anyway, e.g. for the default
    ``1 / sqrt(head_dim)`` under dynamic shapes."""
    if isinstance(scale, (int, float)):
        return float(scale), ""
    expr = sympy.sympify(scale)
    runtime_symbols = OrderedSet(
        symbol
        for node in (query, key)
        for size in node.get_size()[:-1]
        for symbol in sympy.sympify(size).free_symbols
    )
    if expr.free_symbols & runtime_symbols:
        return None, "requires a scale that reads no batch, head or sequence size"
    for symbol in sorted(expr.free_symbols, key=str):
        expr = expr.subs(symbol, V.graph.sizevars.guard_int(symbol))
    return float(expr), ""


def _expr(value):
    """The sympy expression of an int or SymInt size."""
    return value.node.expr if isinstance(value, torch.SymInt) else sympy.Integer(value)


def _size_expr(expr):
    """An int for a static size, else its sympy expression."""
    if isinstance(expr, (int, sympy.Integer)):
        return int(expr)
    expr = V.graph.sizevars.simplify(expr)
    return int(expr) if isinstance(expr, sympy.Integer) else expr


def _ceil_div(value, divisor):
    """Ceil division of an int, SymInt or size expression."""
    if isinstance(value, (int, torch.SymInt)):
        return -(-value // divisor)
    return _size_expr(ceildiv(value, divisor))


def _template_int(value):
    """A size for the kernel builders: the int, or None to read it at runtime."""
    return value if isinstance(value, int) else None


def _template_strides(strides, sequence_length):
    """Strides for the kernel builders: ints, ``("seq", c)`` for ``c`` times the
    runtime ``sequence_length``, or None to read at runtime."""
    encoded: list[int | tuple[str, int] | None] = []
    for stride in strides:
        if isinstance(stride, int):
            encoded.append(stride)
            continue
        ratio = V.graph.sizevars.simplify(_expr(stride) / _expr(sequence_length))
        encoded.append(
            ("seq", int(ratio)) if isinstance(ratio, sympy.Integer) else None
        )
    return tuple(encoded)


def _get_supported_bhsd_stride(node, *, broadcast_batch: bool = False) -> tuple | None:
    """The strides of a 4D tensor the kernels read in place, as ints or SymInts."""
    try:
        sizes = list(_syms(node.get_size()))
        strides = list(_syms(node.get_stride()))
    except (TypeError, ValueError):
        return None
    if len(sizes) != 4 or len(strides) != 4:
        return None
    if strides == _contiguous_strides(sizes):
        return tuple(strides)
    # A zero stride is not a broadcast when the corresponding extent is one.
    if strides[-1] == 1 and all(
        stride > 0 or (stride == 0 and (size == 1 or (dim == 0 and broadcast_batch)))
        for dim, (size, stride) in enumerate(zip(sizes, strides))
    ):
        return tuple(strides)
    return None


def _require_bhsd_stride(node, *, broadcast_batch: bool = False, freeze=True):
    """Copy a 4D tensor the kernels cannot read in place, such as one whose head
    dim is not unit-strided, to dense strides that keep its B/H/S order.  The
    kernels bake the strides in, so the layout is frozen unless ``freeze`` is
    False, for a caller that freezes it once the kernel is chosen."""
    if _get_supported_bhsd_stride(node, broadcast_batch=broadcast_batch) is not None:
        return freeze_irnodes(node) if freeze else node
    try:
        sizes, strides = node.get_size(), node.get_stride()
    except (AttributeError, NotImplementedError):
        return node
    if len(sizes) != 4 or len(strides) != 4:
        return node
    return ExternKernel.require_exact_strides(node, infer_dense_strides(sizes, strides))


def kernel_head_dims(qk_dim: int, v_dim: int) -> tuple[int, int] | None:
    """The supported (QK, V) head dims with the fewest zero-padded columns that
    cover ``(qk_dim, v_dim)``."""
    return flydsl_kernels.interface.kernel_head_dims(qk_dim, v_dim)


def _head_dim_reason(qk_dim: int, v_dim: int) -> str:
    return flydsl_kernels.interface.head_dim_reason(qk_dim, v_dim)


def _pad_head_dim(node, width: int):
    """Zero-pad the head dim of a BHSD tensor to ``width`` in a dense copy that
    keeps its B/H/S order and a zero batch stride."""
    sizes, strides = list(node.get_size()), list(node.get_stride())
    head_dim = V.graph.sizevars.guard_int(sizes[-1])
    if head_dim == width:
        return node
    if not isinstance(node, TensorBox):
        node = TensorBox(node)
    if _sym(strides[0]) == 0 and _sym(sizes[0]) > 1:
        first = _pad_head_dim(lowerings[aten.slice](node, 0, 0, 1), width)
        return lowerings[aten.expand](first, [*sizes[:-1], width])
    padded = constant_pad_nd(node, [0, width - head_dim])
    return ExternKernel.require_exact_strides(
        padded, infer_dense_strides([*sizes[:-1], width], strides)
    )


def _reads_in_place(node, width: int) -> bool:
    """Whether the forward can read K or V at its stored width through a
    ``width``-column view (``kv_head_dims``)."""
    stride = _get_supported_bhsd_stride(node, broadcast_batch=True)
    if stride is None:
        return False
    sizes = _syms(node.get_size())
    if sizes[-1] % 8 or any(bool(value % 8 != 0) for value in stride[:-1]):
        return False
    # Missing columns load from up to row 2 * Sk + width / 8 of each head's
    # buffer view.
    rows = 2 * sizes[2] + width // 8 + 1
    element_size = torch._utils._element_size(node.get_dtype())
    return rows * stride[2] * element_size < _MAX_BUFFER_BYTES


def _unpad_head_dim(node, width: int, stride=None):
    """Return the first ``width`` head-dim columns of a padded result, copied to
    ``stride`` if given."""
    if V.graph.sizevars.guard_int(node.get_size()[-1]) == width:
        return node
    columns = lowerings[aten.slice](node, 3, 0, width)
    if stride is None:
        return columns
    return ExternKernel.require_exact_strides(columns, stride)


def _bhsd_sizes(node):
    """B, H, S, D of a 4D tensor: H and D specialized, B and S as SymInts."""
    return _bhsd_shape(node.get_size())


def _bhsd_shape(size):
    batch, heads, length, dim = size
    return (
        _sym(batch),
        V.graph.sizevars.guard_int(heads),
        _sym(length),
        V.graph.sizevars.guard_int(dim),
    )


def contiguous_block_mask_metadata(*nodes):
    """Copy strided BlockMask metadata, like a row sliced out for decode; the
    kernels address it as contiguous and it is a few KB."""
    return tuple(
        None if node is None else ExternKernel.require_contiguous(node)
        for node in nodes
    )


def _sparse_block_size_reason(sparse_q_block_size, sparse_kv_block_size) -> str:
    sizes = (sparse_q_block_size, sparse_kv_block_size)
    if sizes == (128, 128):
        return ""
    if all(size > 0 for size in sizes):
        return "requires BlockMask metadata that splits or merges into 128x128 blocks"
    return f"requires positive sparse Q/KV block sizes, got {sizes}"


@dataclass(frozen=True)
class _BlockStates:
    """The int8 [B, H, Q blocks, KV blocks] BLOCK_STATE_* of a merged BlockMask,
    one per block of ``block_sizes``."""

    buffer: Any
    block_sizes: tuple[int, int]


def _mask_captures(mask_mod_other_buffers, block_states):
    """The kernels' mask captures: the mask_mod's, then any block states."""
    captures = mask_capture_tensors(mask_mod_other_buffers)
    if block_states is None:
        return captures
    return [*captures, block_states.buffer]


def _get_mask_program_config(
    mask_graph, mask_mod_other_buffers, block_states=None, query=None, key=None
):
    """``block_states`` makes the program drop the empty blocks of a merged
    BlockMask and keep its full ones; ``query`` gives the Q heads it reads.
    ``query`` and ``key`` give the B, Sq and Sk the program reads at runtime."""
    trivial = is_trivial_mask_graph(mask_graph.graph_module)
    if trivial and block_states is None:
        return {
            "MASK_PROGRAM": (),
            "MASK_PROGRAM_OUTPUT": 0,
            "MASK_BUFFER_COUNT": 0,
            "MASK_BUFFER_SHAPES": (),
            "MASK_BUFFER_STRIDES": (),
            "MASK_BUFFER_DTYPES": (),
        }, ""
    mask_program = None
    if not trivial:
        # Next to a capture table, at most MAX_DIRECT_CAPTURES - 1 captures
        # take runtime extents.
        captures = len(mask_capture_tensors(mask_mod_other_buffers))
        mask_program, reason = lower_flydsl_mask_graph(
            mask_graph.graph_module,
            mask_mod_other_buffers,
            static_extents=captures + (block_states is not None)
            >= flydsl_kernels.bwd_utils.MAX_DIRECT_CAPTURES,
            attention_sizes=()
            if query is None or key is None
            else (query.get_size()[0], query.get_size()[2], key.get_size()[2]),
        )
        if mask_program is None:
            return None, f"unsupported mask_mod: {reason}"
    if block_states is not None:
        if query is None:
            return None, "requires backed BlockMask dimensions"
        try:
            num_q_heads = V.graph.sizevars.guard_int(query.get_size()[1])
            shape = list(_syms(block_states.buffer.get_size()))
            shape[1] = V.graph.sizevars.guard_int(block_states.buffer.get_size()[1])
            strides = _syms(block_states.buffer.get_stride())
        except (AttributeError, TypeError, ValueError):
            return None, "requires backed BlockMask dimensions"
        # Kernels address captures with i32 element offsets.
        if math.prod(shape) >= 1 << 31:
            return None, "requires fewer than 2**31 merged BlockMask block states"
        # Extents that follow Sq or Sk are read by the kernels at runtime.
        shape = tuple(map(_template_int, shape))
        strides = tuple(map(_template_int, strides))
        if num_q_heads % shape[1]:
            return None, "requires merged BlockMask block states whose heads divide Hq"
        mask_program = add_block_states(
            mask_program,
            shape=shape,
            strides=strides,
            block_sizes=block_states.block_sizes,
            num_q_heads=num_q_heads,
        )
    if mask_program is None:
        raise AssertionError("expected a lowered mask program")
    return {
        "MASK_PROGRAM": mask_program.instructions,
        "MASK_PROGRAM_OUTPUT": mask_program.output,
        "MASK_BUFFER_COUNT": mask_program.buffer_count,
        "MASK_BUFFER_SHAPES": mask_program.buffer_shapes,
        "MASK_BUFFER_STRIDES": mask_program.buffer_strides,
        "MASK_BUFFER_DTYPES": mask_program.buffer_dtypes,
    }, ""


def _get_score_mod_config(subgraph, score_mod_other_buffers, query, mask_buffer_count):
    """Gate a score_mod's captures; unsupported ops are refused when rendering.
    ``CAPTURE_TABLE``: the captures exceed the kernels' direct capture slots."""
    if is_trivial_score_graph(subgraph.graph_module):
        return (
            {
                "HAS_SCORE_MOD": False,
                "CAPTURE_TABLE": mask_buffer_count
                > flydsl_kernels.bwd_utils.MAX_DIRECT_CAPTURES,
            },
            [],
            "",
        )
    runtime_scalars = OrderedSet(
        buffer.get_name() for buffer in flydsl_runtime_scalars().values()
    )
    tensors = [
        buffer
        for buffer in score_mod_other_buffers
        if not isinstance(buffer, sympy.Expr)
    ]
    capture_table = (
        mask_buffer_count + len(tensors) > flydsl_kernels.bwd_utils.MAX_DIRECT_CAPTURES
    )
    # Capture table entries have static extents; direct captures read theirs
    # from the runtime layout.
    extent = V.graph.sizevars.guard_int if capture_table else _sym
    runtime_extents = False
    for buffer in tensors:
        if buffer.maybe_get_name() in runtime_scalars:
            continue
        if not buffer.get_size():
            # Scalars become [1] device buffers; bf16/fp16 keep their dtype and
            # other floats become fp32, see _prepare_score_mod_captures.
            if not buffer.get_dtype().is_floating_point:
                return (
                    None,
                    [],
                    f"requires floating-point scalar captures, got {buffer.get_dtype()}",
                )
            if buffer.get_dtype() == torch.float64:
                # Promotion would make the score_mod compute in float64.
                return None, [], "requires scalar captures narrower than float64"
            continue
        if buffer.get_dtype() not in _SCORE_MOD_CAPTURE_DTYPES:
            return (
                None,
                [],
                "requires float32/bfloat16/float16 score_mod captures, got "
                f"{buffer.get_dtype()}",
            )
        if buffer.get_device() != query.get_device():
            return None, [], "requires score_mod captures on the query device"
        try:
            sizes = [extent(s) for s in buffer.get_size()]
            strides = [extent(s) for s in buffer.get_stride()]
        except (
            AttributeError,
            TypeError,
            ValueError,
            torch.fx.experimental.symbolic_shapes.GuardOnDataDependentSymNode,
        ):
            return None, [], "requires backed score_mod capture shapes and strides"
        runtime_extents |= not all(isinstance(s, int) for s in (*sizes, *strides))
        if len(sizes) > 4:
            return None, [], "requires score_mod captures of rank <= 4"
        if any(stride < 0 for stride in strides):
            return None, [], "requires score_mod captures with non-negative strides"
        span = 1 + sum((size - 1) * stride for size, stride in zip(sizes, strides))
        if span * buffer.get_dtype().itemsize >= _MAX_BUFFER_BYTES:
            return None, [], "requires score_mod captures smaller than 4 GiB"
    return (
        {
            "HAS_SCORE_MOD": True,
            "SCORE_MOD_BUFFER_COUNT": len(tensors),
            # 0-d captures of other float dtypes are passed as float32.
            "SCORE_MOD_BUFFER_DTYPES": tuple(
                str(
                    buffer.get_dtype()
                    if buffer.get_dtype() in (*_SCORE_MOD_CAPTURE_DTYPES, torch.int64)
                    else torch.float32
                ).removeprefix("torch.")
                for buffer in tensors
            ),
            "CAPTURE_TABLE": capture_table,
            "SCORE_MOD_RUNTIME_EXTENTS": runtime_extents,
        },
        tensors,
        "",
    )


def _prepare_captures(
    score_mod_other_buffers,
    mask_mod_other_buffers,
    block_states,
    device,
    *,
    subgraph=None,
    mask_graph=None,
    attention_sizes=(),
    freeze=True,
):
    score_mod_other_buffers = maybe_realize(list(score_mod_other_buffers or []))
    if subgraph is not None and not is_trivial_score_graph(subgraph.graph_module):
        score_mod_other_buffers += _score_mod_runtime_scalars(
            subgraph, score_mod_other_buffers, attention_sizes, device
        )
    mask_mod_other_buffers = maybe_realize(
        prepare_flydsl_mask_captures(
            list(mask_mod_other_buffers or []),
            device,
            None if mask_graph is None else mask_graph.graph_module,
            attention_sizes,
        )
    )
    if freeze:
        freeze_irnodes(score_mod_other_buffers)
        freeze_irnodes(mask_mod_other_buffers)
    if block_states is not None:
        (state_buffer,) = maybe_realize([block_states.buffer])
        block_states = _BlockStates(state_buffer, block_states.block_sizes)
    return score_mod_other_buffers, mask_mod_other_buffers, block_states


def _score_mod_runtime_scalars(subgraph, buffers, attention_sizes, device):
    """[1] int64 device tensors for the symbols of the integer captures a
    score_mod reads, other than B, Sq, Sk and capture extents, as CuteDSL
    collects aux_scalars: an expression like ``u0 + 1`` is computed in the
    kernel from ``u0``."""
    known = OrderedSet(
        size for size in attention_sizes if isinstance(size, sympy.Symbol)
    )
    for buffer in buffers:
        if not isinstance(buffer, sympy.Expr):
            for size in buffer.get_size():
                known.update(sympy.sympify(size).free_symbols)
    placeholders = [
        node for node in subgraph.graph_module.graph.nodes if node.op == "placeholder"
    ][5:]
    symbols: OrderedSet[sympy.Symbol] = OrderedSet()
    for node, buffer in zip(placeholders, buffers):
        if node.users and is_int_capture(node, buffer):
            symbols.update(
                sorted(
                    (
                        symbol
                        for symbol in buffer.free_symbols - known
                        if symbol.is_integer
                    ),
                    key=lambda symbol: symbol.name,
                )
            )
    return [flydsl_runtime_scalar(symbol, device) for symbol in symbols]


def realize_score_mod_captures(buffers):
    """``maybe_realize`` ``buffers``, copying those that share a buffer name
    with an earlier one, like two views of one tensor: the FlyDSL template
    matches a score_mod's loads to its captures by name."""
    names: OrderedSet[str] = OrderedSet()
    realized = []
    for buffer in maybe_realize(list(buffers)):
        name = None if isinstance(buffer, sympy.Expr) else buffer.maybe_get_name()
        if name in names:
            buffer = ExternKernel.copy_input(buffer)
            name = buffer.get_name()
        if name is not None:
            names.add(name)
        realized.append(buffer)
    return realized


def lowerable_captures(buffers):
    """Box realized captures as ``TensorBox``es, so lowering a mod's ops on a
    capture, like ``score * (temp * 0.5)``, finds a tensor argument."""

    def box(buffer):
        if isinstance(buffer, (StorageBox, ReinterpretView)):
            return TensorBox(buffer)
        if isinstance(buffer, Buffer):
            return TensorBox.create(buffer)
        return buffer

    return [box(buffer) for buffer in buffers]


def _prepare_score_mod_captures(tensors, device):
    """Pass 0-d captures as [1] fp32 device tensors; FlyDSL kernel arguments need a dim."""
    from ...lowering import to_device, to_dtype, view

    prepared = []
    for buffer in tensors:
        if not buffer.get_size():
            if buffer.get_device() != device:
                buffer = to_device(buffer, device)
            if buffer.get_dtype() not in _SCORE_MOD_CAPTURE_DTYPES:
                buffer = to_dtype(buffer, torch.float32)
            (buffer,) = maybe_realize([view(buffer, [1])])
        prepared.append(buffer)
    return prepared


def _is_gfx950_device(device) -> bool:
    if flydsl_kernels.unavailable_reason() or not torch.cuda.is_available():
        return False
    from ...codegen.flydsl.flydsl_scheduling import _get_flydsl_device_arch

    index = device.index if device.index is not None else torch.cuda.current_device()
    return (
        _get_flydsl_device_arch(index) == flydsl_kernels.target.FLEX_ARCH
        and torch.cuda.get_device_properties(index).warp_size
        == flydsl_kernels.target.WAVE_SIZE
    )


def _target_limits(node) -> Any:
    """The ``TargetLimits`` of ``node``'s device."""
    return flydsl_kernels.target.target_limits(node.get_device())


def _bhsd_spec(node, sequence_length, size=None, stride=None):
    """The ``TensorSpec`` of a BHSD tensor: heads and head dim as ints, other
    sizes and strides as ints or SymInts, with the kernels' stride encoding."""
    stride = _syms(node.get_stride() if stride is None else stride)
    return flydsl_kernels.interface.TensorSpec(
        _bhsd_shape(node.get_size() if size is None else size),
        stride,
        node.get_dtype(),
        _template_strides(stride, sequence_length),
    )


def _specs(nodes):
    return tuple(
        flydsl_kernels.interface.TensorSpec(
            _syms(node.get_size()), _syms(node.get_stride()), node.get_dtype()
        )
        for node in nodes
    )


def _score_mod_capture_specs(tensors):
    """The specs of ``_prepare_score_mod_captures(tensors)``, without lowering."""
    specs = []
    for node in tensors:
        if node.get_size():
            specs.extend(_specs([node]))
            continue
        dtype = node.get_dtype()
        if dtype not in _SCORE_MOD_CAPTURE_DTYPES:
            dtype = torch.float32
        specs.append(flydsl_kernels.interface.TensorSpec((1,), (1,), dtype))
    return tuple(specs)


def _forward_specs(query, key, value, lists, out_width):
    """``TensorSpec``s of Q, K, V, the [B, Hq, Sq, ``out_width``] output and
    the BlockMask ``lists``."""
    seq_q, seq_kv = _sym(query.get_size()[2]), _sym(key.get_size()[2])
    out_size = [*query.get_size()[:3], out_width]
    out_stride = infer_dense_strides(out_size, query.get_stride())
    return (
        _bhsd_spec(query, seq_q),
        _bhsd_spec(key, seq_kv),
        _bhsd_spec(value, seq_kv),
        _bhsd_spec(query, seq_q, out_size, out_stride),
    ), _specs(lists)


def _mask_program(mask_graph, mask_mod_other_buffers, block_states, query, key):
    """``(program, reason)``: the lowered mask_mod, None for a trivial one."""
    mask_config, reason = _get_mask_program_config(
        mask_graph, mask_mod_other_buffers, block_states, query, key
    )
    if mask_config is None:
        return None, reason
    if not mask_config["MASK_PROGRAM"] and not mask_config["MASK_BUFFER_COUNT"]:
        return None, ""
    return (
        flydsl_kernels.mask_compiler.MaskProgram(
            mask_config["MASK_PROGRAM"],
            mask_config["MASK_PROGRAM_OUTPUT"],
            mask_config["MASK_BUFFER_SHAPES"],
            mask_config["MASK_BUFFER_STRIDES"],
            mask_config["MASK_BUFFER_DTYPES"],
        ),
        "",
    )


def _causal_block_mask_window(query, key, mask_graph, block_mask):
    """``flydsl.kernels.flex_attention.interface.causal_block_mask_window`` of
    a mask_mod without captures over ``block_mask``."""
    mask, _ = _mask_program(mask_graph, (), None, query, key)
    try:
        query_spec = _bhsd_spec(query, _sym(query.get_size()[2]))
        key_spec = _bhsd_spec(key, _sym(key.get_size()[2]))
        lists = _specs(block_mask)
    except (AttributeError, TypeError, ValueError):
        return False, None
    return flydsl_kernels.interface.causal_block_mask_window(
        query_spec, key_spec, mask, lists
    )


def _forward_out_width(value, kv_head_dims, qo_in_place):
    """The output's head dim: the stored V width with Q and O kept in place,
    else the width the kernels compute."""
    if qo_in_place:
        return kv_head_dims[1]
    if kv_head_dims is not None:
        padded = kernel_head_dims(*kv_head_dims)
        if padded is not None:
            return padded[1]
    return V.graph.sizevars.guard_int(value.get_size()[-1])


def _get_flydsl_forward_config(
    *,
    query,
    key,
    value,
    kv_num_blocks,
    kv_indices,
    full_kv_num_blocks,
    full_kv_indices,
    subgraph,
    mask_graph,
    score_mod_other_buffers,
    mask_mod_other_buffers,
    scale,
    sparse_q_block_size,
    sparse_kv_block_size,
    variant="fused",
    write_max_scores=True,
    score_mod_inputs=None,
    block_states=None,
    kv_head_dims=None,
    qo_in_place=False,
    head_slow_order=False,
    split_kv=False,
    single_pass=False,
    dualwave_causal=False,
    dualwave_wide=False,
    block_mask_is_dense=False,
):
    """``(config, options, mask, score_mod_inputs, reason)`` of a forward
    ``variant`` (see ``flydsl.kernels.flex_attention.interface``), planned on
    the symbolic shapes; the kernels plan it again at runtime.

    ``kv_head_dims``: the stored K/V widths, read in place at ``query``'s
    padded head dims, or with ``qo_in_place`` at the padded dims that cover
    them, Q and O then also kept at their stored widths. ``block_states``: see
    ``_prepare_block_mask``."""
    interface = flydsl_kernels.interface
    dualwave = variant == "dualwave"

    def refuse(reason):
        return None, None, None, None, reason

    device = query.get_device()
    if device is None or device.type != "cuda" or not _is_gfx950_device(device):
        return refuse("requires ROCm gfx950 and the FlyDSL runtime")
    if full_kv_num_blocks is None or full_kv_indices is None:
        return refuse("requires full_kv_num_blocks/full_kv_indices metadata")
    lists = (kv_num_blocks, kv_indices, full_kv_num_blocks, full_kv_indices)
    if any(node.get_device() != device for node in lists):
        return refuse("requires BlockMask metadata on the query device")
    try:
        block_sizes = tuple(
            V.graph.sizevars.guard_int(size)
            for size in (sparse_q_block_size, sparse_kv_block_size)
        )
        scale_value, reason = _static_scale(scale, query, key)
        if scale_value is None:
            return refuse(reason)
        out_width = _forward_out_width(value, kv_head_dims, qo_in_place)
        (query_spec, key_spec, value_spec, out_spec), list_specs = _forward_specs(
            query, key, value, lists, out_width
        )
    except (AttributeError, NotImplementedError, TypeError, ValueError):
        return refuse("requires backed tensor and BlockMask dimensions")
    if dualwave and block_sizes != (128, 128):
        return refuse("requires sparse Q/KV block sizes of 128")
    reason = _sparse_block_size_reason(*block_sizes)
    if reason:
        return refuse(reason)
    mask, reason = _mask_program(
        mask_graph, mask_mod_other_buffers, block_states, query, key
    )
    if reason:
        return refuse(reason)
    if mask_capture_tensors(mask_mod_other_buffers) and not (
        dualwave or (mask is not None and mask.buffer_count)
    ):
        return refuse("does not support captured mask_mod buffers")
    score_mod_config, score_mod_tensors, reason = _get_score_mod_config(
        subgraph, score_mod_other_buffers, query, 0
    )
    if score_mod_config is None:
        return refuse(f"unsupported score_mod: {reason}")
    has_score_mod = score_mod_config["HAS_SCORE_MOD"]
    if not has_score_mod:
        score_mod_inputs = []
    try:
        score_mod_specs = (
            _score_mod_capture_specs(score_mod_tensors)
            if score_mod_inputs is None
            else _specs(score_mod_inputs)
        )
    except (AttributeError, TypeError, ValueError):
        return refuse(
            "unsupported score_mod: requires backed score_mod capture shapes and strides"
        )
    options = interface.ForwardOptions(
        scale=scale_value,
        write_max_scores=bool(write_max_scores),
        variant=variant,
        kv_head_dims=None if kv_head_dims is None else tuple(kv_head_dims),
        qo_head_dims=(
            (V.graph.sizevars.guard_int(query.get_size()[-1]), out_width)
            if qo_in_place
            else None
        ),
        block_states=block_states is not None,
        head_slow_order=bool(head_slow_order),
        split_kv=split_kv,
        single_pass=bool(single_pass),
        dualwave_causal=bool(dualwave_causal),
        dualwave_wide=bool(dualwave_wide),
        block_mask_is_dense=bool(block_mask_is_dense),
        target_limits=tuple(_target_limits(query)),
    )
    try:
        config, reason = interface.forward_config(
            query_spec,
            key_spec,
            value_spec,
            out_spec,
            list_specs,
            options=options,
            mask=mask,
            has_score_mod=has_score_mod,
            score_mod_buffers=score_mod_specs,
        )
    except (
        TypeError,
        ValueError,
        torch.fx.experimental.symbolic_shapes.GuardOnDataDependentSymNode,
    ):
        return refuse("requires backed tensor dimensions")
    if config is None:
        return refuse(reason)
    if score_mod_inputs is None:
        score_mod_inputs = _prepare_score_mod_captures(score_mod_tensors, device)
    return config, options, mask, score_mod_inputs, ""


def maybe_append_flydsl_forward_choice(
    choices,
    *,
    query,
    key,
    value,
    logsumexp,
    max_scores,
    kv_num_blocks,
    kv_indices,
    full_kv_num_blocks,
    full_kv_indices,
    layout,
    subgraph,
    mask_graph,
    score_mod_other_buffers,
    mask_mod_other_buffers,
    subgraph_buffer=None,
    **kwargs,
):
    """Offer a FlyDSL forward (see ``_get_flydsl_forward_config``); returns
    its config, or None and why it is not offered."""
    config, options, mask, score_mod_inputs, reason = _get_flydsl_forward_config(
        query=query,
        key=key,
        value=value,
        kv_num_blocks=kv_num_blocks,
        kv_indices=kv_indices,
        full_kv_num_blocks=full_kv_num_blocks,
        full_kv_indices=full_kv_indices,
        subgraph=subgraph,
        mask_graph=mask_graph,
        score_mod_other_buffers=score_mod_other_buffers,
        mask_mod_other_buffers=mask_mod_other_buffers,
        **kwargs,
    )
    if config is None:
        return None, reason
    mask_inputs = []
    if mask is not None and mask.buffer_count:
        mask_inputs = _mask_captures(mask_mod_other_buffers, kwargs.get("block_states"))
        if len(mask_inputs) != mask.buffer_count:
            return None, "mask_mod capture count changed during lowering"
    mod_kwargs: dict[str, Any] = {}
    has_score_mod = not is_trivial_score_graph(subgraph.graph_module)
    if has_score_mod:
        if subgraph_buffer is None:
            return None, "score_mod requires its lowered subgraph"
        # The rendered score_mod matches loads to aux_buffers by name.
        mod_kwargs = {
            "subgraphs": [subgraph_buffer],
            "aux_buffers": [
                buffer
                for buffer in score_mod_other_buffers
                if not isinstance(buffer, sympy.Expr)
            ],
            "runtime_aux": not config.capture_table,
            "runtime_sizes": (
                query.get_size()[0],
                query.get_size()[2],
                key.get_size()[2],
            ),
        }
    template = (
        flex_flydsl_dualwave_forward_template
        if config.variant == "dualwave"
        else flex_flydsl_forward_template
    )
    choices_before = len(choices)
    error = template.maybe_append_choice(
        choices,
        input_nodes=[
            query,
            key,
            value,
            logsumexp,
            max_scores,
            kv_num_blocks,
            kv_indices,
            full_kv_num_blocks,
            full_kv_indices,
            *mask_inputs,
            *score_mod_inputs,
        ],
        mutated_inputs=[logsumexp, max_scores],
        layout=layout,
        **mod_kwargs,
        OPTIONS=dataclasses.asdict(
            dataclasses.replace(options, variant=config.variant)
        ),
        MASK=None if mask is None else dataclasses.astuple(mask),
        RUNTIME=config.runtime,
        HAS_SCORE_MOD=has_score_mod,
        MASK_BUFFER_COUNT=len(mask_inputs),
        SCORE_MOD_BUFFER_COUNT=len(score_mod_inputs),
    )
    if len(choices) == choices_before:
        return None, f"FlyDSL template registration failed: {error}"
    return config, ""


def _mod_inputs(
    *,
    mask_buffer_count,
    has_score_mod,
    capture_table,
    query,
    key,
    subgraph,
    subgraph_buffer,
    score_mod_other_buffers,
    mask_mod_other_buffers,
    block_states,
):
    """(capture inputs, template kwargs, reason) of a kernel's mask_mod and
    score_mod; the inputs are None if they cannot be lowered."""
    inputs: list[Any] = []
    mod_kwargs: dict[str, Any] = {}
    if mask_buffer_count:
        mask_captures = _mask_captures(mask_mod_other_buffers, block_states)
        if len(mask_captures) != mask_buffer_count:
            return None, mod_kwargs, "mask_mod capture count changed during lowering"
        inputs.extend(mask_captures)
    if has_score_mod:
        if subgraph_buffer is None:
            return None, mod_kwargs, "score_mod requires its lowered subgraph"
        _, score_mod_tensors, _ = _get_score_mod_config(
            subgraph, score_mod_other_buffers, query, mask_buffer_count
        )
        inputs.extend(
            _prepare_score_mod_captures(score_mod_tensors, query.get_device())
        )
        # The rendered mods match loads to aux_buffers by name.
        mod_kwargs = {
            "subgraphs": [subgraph_buffer],
            "aux_buffers": score_mod_tensors,
            "runtime_aux": not capture_table,
            "runtime_sizes": (
                query.get_size()[0],
                query.get_size()[2],
                key.get_size()[2],
            ),
        }
    return inputs, mod_kwargs, ""


# The dense index list grows as Sq * Sk; past this it is built in the graph
# rather than kept alive as a graph constant.
_MAX_DENSE_METADATA_CONSTANT_BYTES = 1 << 20


def is_noop_block_mask(
    kv_num_blocks, full_kv_num_blocks, sparse_block_sizes, mask_graph
) -> bool:
    """Whether the BlockMask is the frontend's no-mask sentinel: one block
    spanning Sq and Sk, no full blocks and a trivial mask_mod. Other metadata
    may drop rows, so it is kept."""
    return (
        full_kv_num_blocks is None
        and all(size == _LARGE_SPARSE_BLOCK_SIZE for size in sparse_block_sizes)
        and kv_num_blocks is not None
        and list(kv_num_blocks.get_size()) == [1, 1, 1]
        and is_trivial_mask_graph(mask_graph.graph_module)
    )


@functools.lru_cache(maxsize=16)
def _dense_metadata_constants(device, num_q_blocks, num_kv_blocks):
    """Cached, so a graph's attentions share one set of constants."""
    shape = [1, 1, num_q_blocks]
    with torch.utils._python_dispatch._disable_current_modes():
        return (
            torch.zeros(shape, dtype=torch.int32, device=device),
            torch.zeros([*shape, 1], dtype=torch.int32, device=device),
            torch.full(shape, num_kv_blocks, dtype=torch.int32, device=device),
            torch.arange(num_kv_blocks, dtype=torch.int32, device=device)
            .expand(*shape, num_kv_blocks)
            .contiguous(),
        )


def _empty_full_blocks(kv_num_blocks):
    """Full block lists listing nothing, for a BlockMask built without them."""
    shape = list(kv_num_blocks.get_size())
    device = kv_num_blocks.get_device()
    return (
        full(shape, 0, dtype=torch.int32, device=device),
        full([*shape, 1], 0, dtype=torch.int32, device=device),
    )


def _create_dense_metadata(query, key):
    """Materialize only the forward metadata for the frontend's no-mask sentinel."""
    num_q_blocks, num_kv_blocks = (
        _ceil_div(_size_expr(node.get_size()[2]), 128) for node in (query, key)
    )
    shape = [1, 1, num_q_blocks]
    device = query.get_device()
    if (
        isinstance(num_q_blocks, int)
        and isinstance(num_kv_blocks, int)
        and num_q_blocks * num_kv_blocks * 4 <= _MAX_DENSE_METADATA_CONSTANT_BYTES
    ):
        # Graph constants: four tiny kernels per call cost as much as a small
        # attention. Dynamic or large block counts build the buffers below.
        tensors = _dense_metadata_constants(device, num_q_blocks, num_kv_blocks)
        return tuple(V.graph.add_tensor_constant(tensor) for tensor in tensors)
    return (
        full(shape, 0, dtype=torch.int32, device=device),
        full([*shape, 1], 0, dtype=torch.int32, device=device),
        full(shape, num_kv_blocks, dtype=torch.int32, device=device),
        Pointwise.create(
            device=device,
            dtype=torch.int32,
            ranges=[*shape, num_kv_blocks],
            inner_fn=lambda index: ops.index_expr(index[-1], torch.int32),
        ),
    )


def _prepare_block_mask(
    query,
    key,
    metadata,
    sparse_q_block_size,
    sparse_kv_block_size,
    *,
    merge_decode_heads=True,
):
    """The block lists, block sizes and ``_BlockStates`` (or None) the kernels
    read: ``flydsl.kernels.flex_attention.block_mask.prepare_block_mask``,
    traced into the graph since the lists are runtime inputs."""
    from torch.fx.experimental.proxy_tensor import make_fx

    from ...codegen.subgraph import inline_subgraph_to_ir_nodes
    from ...decomposition import select_decomp_table
    from ...ir import ir_node_to_tensor

    unchanged = (*metadata, sparse_q_block_size, sparse_kv_block_size, None)
    if any(node is None for node in metadata):
        return unchanged
    try:
        block_sizes = tuple(
            V.graph.sizevars.guard_int(size)
            for size in (sparse_q_block_size, sparse_kv_block_size)
        )
    except (TypeError, ValueError):
        return unchanged
    result = {}

    def prepare(query, key, *lists):
        prepared = flydsl_kernels.block_mask.prepare_block_mask(
            query,
            key,
            *lists,
            block_sizes=block_sizes,
            merge_decode_heads=merge_decode_heads,
        )
        result["prepared"] = prepared
        states = () if prepared.states is None else (prepared.states,)
        return (*prepared.lists, *states)

    inputs = [
        TensorBox(node) if isinstance(node, StorageBox) else node
        for node in (query, key, *metadata)
    ]
    with V.fake_mode:
        graph = make_fx(
            prepare, decomposition_table=select_decomp_table(), tracing_mode="symbolic"
        )(*(ir_node_to_tensor(node) for node in inputs))
    prepared = result["prepared"]
    if all(
        output.op == "placeholder"
        for output in graph.graph.find_nodes(op="output")[0].args[0]
    ):
        return (*metadata, *prepared.block_sizes, None)
    *lists, states = [
        *inline_subgraph_to_ir_nodes(graph, inputs, "flydsl_block_mask"),
        None,
    ][:5]
    lists = maybe_realize(lists)
    if states is not None:
        states = _BlockStates(maybe_realize([states])[0], prepared.state_block_sizes)
    return (*lists, *prepared.block_sizes, states)


def create_flydsl_flex_attention_kernel(
    *,
    query,
    key,
    value,
    kv_num_blocks,
    kv_indices,
    full_kv_num_blocks,
    full_kv_indices,
    subgraph,
    mask_graph,
    score_mod_other_buffers,
    mask_mod_other_buffers,
    scale,
    sparse_q_block_size,
    sparse_kv_block_size,
    subgraph_buffer,
    mask_graph_buffer,
    write_max_scores=True,
    dualwave_causal=False,
    head_slow_order=True,
    split_kv=False,
    dualwave_wide=False,
    single_pass=True,
):
    """Lower the explicitly selected FlyDSL backend independently of Triton."""
    unavailable = flydsl_kernels.unavailable_reason()
    if unavailable:
        raise RuntimeError(
            f"BACKEND='FLYDSL' but the FlyDSL flex kernels are unavailable: "
            f"{unavailable}. Use BACKEND='TRITON' for this flex_attention call."
        )
    block_mask_is_dense = is_noop_block_mask(
        kv_num_blocks,
        full_kv_num_blocks,
        (sparse_q_block_size, sparse_kv_block_size),
        mask_graph,
    )
    if block_mask_is_dense:
        (
            kv_num_blocks,
            kv_indices,
            full_kv_num_blocks,
            full_kv_indices,
        ) = _create_dense_metadata(query, key)
        sparse_q_block_size = sparse_kv_block_size = 128
    elif full_kv_num_blocks is None and kv_num_blocks is not None:
        full_kv_num_blocks, full_kv_indices = _empty_full_blocks(kv_num_blocks)
    kv_num_blocks, kv_indices, full_kv_num_blocks, full_kv_indices = (
        contiguous_block_mask_metadata(
            kv_num_blocks, kv_indices, full_kv_num_blocks, full_kv_indices
        )
    )

    (
        query,
        key,
        value,
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
    ) = maybe_realize(
        [
            query,
            key,
            value,
            kv_num_blocks,
            kv_indices,
            full_kv_num_blocks,
            full_kv_indices,
        ]
    )
    *metadata, sparse_q_block_size, sparse_kv_block_size, block_states = (
        _prepare_block_mask(
            query,
            key,
            (kv_num_blocks, kv_indices, full_kv_num_blocks, full_kv_indices),
            sparse_q_block_size,
            sparse_kv_block_size,
        )
    )
    kv_num_blocks, kv_indices, full_kv_num_blocks, full_kv_indices = freeze_irnodes(
        metadata
    )
    score_mod_other_buffers, mask_mod_other_buffers, block_states = _prepare_captures(
        score_mod_other_buffers,
        mask_mod_other_buffers,
        block_states,
        query.get_device(),
        subgraph=subgraph,
        mask_graph=mask_graph,
        attention_sizes=(query.get_size()[0], query.get_size()[2], key.get_size()[2]),
    )

    batch, heads, seq_q, _ = query.get_size()
    query_stride = query.get_stride()
    qk_dim, v_dim = (
        V.graph.sizevars.guard_int(node.get_size()[-1]) for node in (query, value)
    )
    padded_dims = kernel_head_dims(qk_dim, v_dim)
    kv_splits = 1
    try:
        kv_splits, reason = flydsl_kernels.interface.forward_kv_splits(
            split_kv,
            _bhsd_spec(query, _sym(seq_q)),
            _bhsd_spec(key, _sym(key.get_size()[2])),
            padded_dims,
            _target_limits(query),
        )
    except (AttributeError, TypeError, ValueError):
        reason = "unsupported tensor sizes"
    if reason:
        perf_hint_log.info("FlyDSL flex forward ignores FLYDSL_SPLIT_KV: %s", reason)
    kv_head_dims = None
    qo_in_place = False
    out_width = v_dim
    if padded_dims is not None and padded_dims != (qk_dim, v_dim):
        key, value = (
            _require_bhsd_stride(node, broadcast_batch=True) for node in (key, value)
        )
        one_launch = (
            flydsl_kernels.plan.forward_value_slice(*padded_dims, _target_limits(query))
            == padded_dims[1]
        )
        if one_launch and all(
            _reads_in_place(node, width)
            for node, width in zip((key, value), padded_dims, strict=True)
        ):
            kv_head_dims = (qk_dim, v_dim)
            query = _require_bhsd_stride(query)
            # The dual-wave wide variant takes zero-padded Q and O rows.
            qo_in_place = (
                v_dim % 16 == 0
                and kv_splits == 1
                and not dualwave_wide
                and _reads_in_place(query, padded_dims[0])
            )
        else:
            key = _pad_head_dim(key, padded_dims[0])
            value = _pad_head_dim(value, padded_dims[1])
        if not qo_in_place:
            query = _pad_head_dim(query, padded_dims[0])
            out_width = padded_dims[1]
    out_size = [batch, heads, seq_q, out_width]
    layout = FixedLayout(
        query.get_device(),
        query.get_dtype(),
        out_size,
        stride=infer_dense_strides(out_size, query_stride),
    )
    query = _require_bhsd_stride(query)
    key, value = (
        _require_bhsd_stride(node, broadcast_batch=True) for node in (key, value)
    )
    logsumexp = empty_strided(
        [batch, heads, seq_q], None, dtype=torch.float32, device=query.get_device()
    )
    max_scores = empty_strided(
        [batch, heads, seq_q], None, dtype=torch.float32, device=query.get_device()
    )
    score_mod_inputs = (
        []
        if is_trivial_score_graph(subgraph.graph_module)
        else _prepare_score_mod_captures(
            [b for b in score_mod_other_buffers if not isinstance(b, sympy.Expr)],
            query.get_device(),
        )
    )
    mask_captures = _mask_captures(mask_mod_other_buffers, block_states)
    choices: list[Any] = []
    choice_kwargs = dict(
        query=query,
        key=key,
        value=value,
        logsumexp=logsumexp,
        max_scores=max_scores,
        kv_num_blocks=kv_num_blocks,
        kv_indices=kv_indices,
        full_kv_num_blocks=full_kv_num_blocks,
        full_kv_indices=full_kv_indices,
        layout=layout,
        subgraph=subgraph,
        mask_graph=mask_graph,
        score_mod_other_buffers=score_mod_other_buffers,
        mask_mod_other_buffers=mask_mod_other_buffers,
        scale=scale,
        sparse_q_block_size=sparse_q_block_size,
        sparse_kv_block_size=sparse_kv_block_size,
        write_max_scores=write_max_scores,
        subgraph_buffer=subgraph_buffer,
        score_mod_inputs=score_mod_inputs,
        block_states=block_states,
        head_slow_order=head_slow_order and block_mask_is_dense,
        kv_head_dims=kv_head_dims,
        dualwave_causal=dualwave_causal,
        block_mask_is_dense=block_mask_is_dense,
    )
    autotuning = config.flydsl_enable_autotuning
    # Without autotuning, dense prefill takes the dual-wave forward where it is
    # faster, also at its 4-wave head dims.
    default_wide = (
        kv_head_dims is None
        and (qk_dim, v_dim) in flydsl_kernels.interface.DUALWAVE_WIDE_DEFAULT_HEAD_DIMS
    )
    forward_config, reason = maybe_append_flydsl_forward_choice(
        choices,
        **choice_kwargs,
        variant="fused" if autotuning else "auto",
        qo_in_place=qo_in_place,
        split_kv=split_kv,
        single_pass=single_pass,
        dualwave_wide=dualwave_wide or (default_wide and not autotuning),
    )
    if forward_config is None:
        raise RuntimeError(
            "BACKEND='FLYDSL' but the FlyDSL flex forward candidate "
            f"could not be registered: {reason}. Use BACKEND='TRITON' for this "
            "flex_attention call."
        )
    if autotuning:
        dualwave, reason = maybe_append_flydsl_forward_choice(
            choices, **choice_kwargs, variant="dualwave", dualwave_wide=dualwave_wide
        )
        if dualwave is None:
            perf_hint_log.debug("FlyDSL dual-wave flex forward not offered: %s", reason)
    out, _ = autotune_select_algorithm(
        "flex_attention_flydsl",
        choices,
        [
            query,
            key,
            value,
            logsumexp,
            max_scores,
            kv_num_blocks,
            kv_indices,
            full_kv_num_blocks,
            full_kv_indices,
            *mask_captures,
            *score_mod_inputs,
        ],
        layout,
        input_gen_fns={
            5: create_num_blocks_fake_generator(kv_indices),
            6: create_indices_fake,
            7: create_num_blocks_fake_generator(full_kv_indices),
            8: create_indices_fake,
        },
    )
    out.data.data.subgraph_inps = list(score_mod_other_buffers) + list(
        mask_mod_other_buffers
    )
    out.data.data.subgraph_outs = get_fwd_subgraph_outputs(
        subgraph_buffer, mask_graph_buffer
    )
    out = _unpad_head_dim(
        out, v_dim, infer_dense_strides([batch, heads, seq_q, v_dim], query_stride)
    )
    return out, logsumexp, max_scores
