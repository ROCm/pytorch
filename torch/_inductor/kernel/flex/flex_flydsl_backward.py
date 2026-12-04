# mypy: allow-untyped-defs

import dataclasses
import math
from collections.abc import Sequence
from typing import Any, NamedTuple

import sympy

import torch
from torch._dynamo.utils import counters
from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols

from ...codegen.flydsl.flydsl_flex_kernel import FlyDSLFlexTemplate, unsupported_mod_op
from ...ir import (
    ExternKernel,
    FixedLayout,
    Pointwise,
    ShapeAsConstantBuffer,
    Subgraph,
    TensorBox,
)
from ...lowering import constant_pad_nd, empty_strided, lowerings, to_dtype, view
from ...select_algorithm import autotune_select_algorithm
from ...virtualized import ops, V
from . import flydsl_kernels
from .common import (
    create_indices_fake,
    create_num_blocks_fake_generator,
    freeze_irnodes,
    infer_dense_strides,
    load_flex_template,
    maybe_realize,
)
from .flex_flash_attention import is_trivial_score_graph
from .flex_flydsl_attention import (
    _bhsd_sizes,
    _bhsd_spec,
    _BlockStates,
    _ceil_div,
    _create_dense_metadata,
    _empty_full_blocks,
    _expr,
    _FLYDSL_DTYPES,
    _get_score_mod_config,
    _get_supported_bhsd_stride,
    _head_dim_reason,
    _is_gfx950_device,
    _mask_program,
    _mod_inputs,
    _pad_head_dim,
    _prepare_block_mask,
    _prepare_captures,
    _require_bhsd_stride,
    _score_mod_capture_specs,
    _size_expr,
    _sparse_block_size_reason,
    _specs,
    _static_scale,
    _sym,
    _syms,
    _target_limits,
    _unpad_head_dim,
    contiguous_block_mask_metadata,
    is_noop_block_mask,
    kernel_head_dims,
    mask_capture_tensors,
)


flex_flydsl_backward_template = FlyDSLFlexTemplate(
    name="flex_flydsl_backward", source=load_flex_template("flydsl_backward")
)
flex_flydsl_split_backward_template = FlyDSLFlexTemplate(
    name="flex_flydsl_split_backward",
    source=load_flex_template("flydsl_split_backward"),
)

aten = torch.ops.aten

_METADATA_BLOCK_SIZE = 128
# Buffer descriptors start at each (batch, head) slab and bound it in bytes.
_MAX_SLAB_BYTES = 1 << 32
# Inductor's sum over a short leading dim reads the partials uncoalesced; an
# unrolled fp32 add is several times faster up to this many query batches.
_MAX_UNROLLED_BATCH_SUM = 32

perf_hint_log = torch._logging.getArtifactLogger(__name__, "perf_hints")


class _FusedBackward(NamedTuple):
    """A fused backward config with the options and mask program it was
    planned for."""

    config: Any
    options: Any
    mask: Any
    has_score_mod: bool


def _record_backward_fallback(reason: str) -> None:
    counters["inductor"]["flydsl_flex_bwd_fallback"] += 1
    perf_hint_log.info(
        "FlyDSL flex attention backward falling back to Triton: %s", reason
    )


def _early_fallback_reason(
    query,
    key,
    value,
    fw_subgraph,
    joint_outputs,
    kv_num_blocks,
    *,
    dq_accum_fp32,
    block_mask_is_dense,
    out=None,
    grad_out=None,
    grad_logsumexp=None,
    sparse_block_sizes=(128, 128),
    fw_subgraph_buffer=None,
    check_dq_workspace=True,
) -> str:
    """Why the backward falls back, for reasons that the inputs as given show,
    checked before the lowering pads, tiles or splits anything; the full config
    check repeats them. Specializes the head counts and head dims.
    ``check_dq_workspace=False`` skips the fused kernel's dQ workspace limit,
    which the split backward does not need."""
    device = query.get_device()
    if device is None or device.type != "cuda" or not _is_gfx950_device(device):
        return "FlyDSL flex bwd requires ROCm gfx950 and the FlyDSL runtime"
    if query.get_dtype() not in _FLYDSL_DTYPES:
        return f"FlyDSL flex bwd supports BF16 and FP16 only, got {query.get_dtype()}"
    if not is_trivial_score_graph(fw_subgraph.graph_module):
        if joint_outputs is None:
            return "FlyDSL flex bwd score_mod requires its joint graph"
        if joint_outputs.captured_grads_compute or joint_outputs.mutated_grads:
            return "FlyDSL flex bwd does not support gradients for captured tensors"
        for subgraph in (fw_subgraph_buffer, joint_outputs.grad_input):
            if reason := unsupported_mod_op(subgraph):
                return f"FlyDSL flex bwd {reason}"
    nodes = (query, key, value, kv_num_blocks)
    if any(
        free_unbacked_symbols(size)
        for node in nodes
        if node is not None
        for size in node.get_size()
    ):
        return "FlyDSL flex bwd requires backed sizes"
    try:
        (
            (batch, heads, seq_q, qk_dim),
            (key_batch, key_heads, seq_kv, key_dim),
            (value_batch, value_heads, value_seq, v_dim),
        ) = (_bhsd_sizes(node) for node in (query, key, value))
        out_shapes = [
            None if node is None else list(_syms(node.get_size()))
            for node in (out, grad_out, grad_logsumexp)
        ]
        mask_batch, mask_heads = (
            (None, None)
            if block_mask_is_dense or kv_num_blocks is None
            else (
                _sym(kv_num_blocks.get_size()[0]),
                V.graph.sizevars.guard_int(kv_num_blocks.get_size()[1]),
            )
        )
        sparse_block_sizes = [
            V.graph.sizevars.guard_int(size) for size in sparse_block_sizes
        ]
    except (AttributeError, TypeError, ValueError):
        return ""
    if value_batch != key_batch or key_batch not in (1, batch):
        return "FlyDSL flex bwd requires a K/V batch of 1 or the Q batch"
    if key_dim != qk_dim:
        return "FlyDSL flex bwd requires matching Q/K head dims"
    if (value_heads, value_seq) != (key_heads, seq_kv):
        return "FlyDSL flex bwd requires K and V to share heads and length"
    if key_heads <= 0 or heads % key_heads:
        return "FlyDSL flex bwd requires Q heads divisible by KV heads"
    dims = kernel_head_dims(qk_dim, v_dim)
    if dims is None:
        return f"FlyDSL flex bwd {_head_dim_reason(qk_dim, v_dim)}"
    expected_shapes = ([batch, heads, seq_q, v_dim],) * 2 + ([batch, heads, seq_q],)
    for name, shape, expected in zip(
        ("OUT", "grad_out", "grad_logsumexp"), out_shapes, expected_shapes
    ):
        if shape is not None and shape != expected:
            dims_text = "[B, Hq, Sq, Dv]" if len(expected) == 4 else "[B, Hq, Sq]"
            return f"FlyDSL flex bwd requires {name} shape {dims_text}"
    for name, node in (("OUT", out), ("grad_out", grad_out)):
        if node is not None and node.get_dtype() != query.get_dtype():
            return f"FlyDSL flex bwd requires {name} in the query dtype"
    if min(sparse_block_sizes) <= 0:
        return f"FlyDSL flex bwd {_sparse_block_size_reason(*sparse_block_sizes)}"
    if check_dq_workspace:
        reason = flydsl_kernels.interface.dq_workspace_reason(
            batch, heads, seq_q, dims[0], dq_accum_fp32
        )
        if reason:
            return f"FlyDSL flex bwd {reason}"
    if mask_batch not in (None, 1, batch):
        return "FlyDSL flex bwd BlockMask batch dimension must be 1 or B"
    if mask_heads not in (None, 1, key_heads, heads):
        return "FlyDSL flex bwd BlockMask head dimension must be 1, KV heads or Q heads"
    return ""


def _get_flydsl_flex_attention_backward_config(
    fw_subgraph: Subgraph,
    mask_graph: Subgraph,
    query: TensorBox,
    score_mod_other_buffers: Sequence[TensorBox] | None = None,
    *,
    key: TensorBox,
    value: TensorBox,
    out: TensorBox | None = None,
    grad_out: TensorBox | None = None,
    grad_logsumexp: TensorBox | None = None,
    mask_mod_other_buffers: Sequence[TensorBox] | None = None,
    kv_num_blocks: TensorBox | None = None,
    kv_indices: TensorBox | None = None,
    full_kv_num_blocks: TensorBox | None = None,
    full_kv_indices: TensorBox | None = None,
    scale: float | None = None,
    sparse_q_block_size: int | None = None,
    sparse_kv_block_size: int | None = None,
    dq_accum_fp32: bool = True,
    block_mask_is_dense: bool = False,
    joint_outputs: Any = None,
    block_states: _BlockStates | None = None,
    single_pass: bool = False,
    dq_slot_limit: int | None = None,
    gradient_sources: Sequence[TensorBox] | None = None,
) -> tuple[_FusedBackward | None, str]:
    """The fused backward (see ``flydsl.kernels.flex_attention.interface``),
    planned on the symbolic shapes; the kernels plan it again at runtime.
    dQ, dK and dV follow ``gradient_sources``' layouts, by default Q, K and V's
    (see ``_gradient_layouts``). With
    ``single_pass``, take the backward of ``backward_single_pass`` dims.
    ``dq_slot_limit`` caps the private dQ slots (see ``choose_dq_partitions``)."""
    score_mod_other_buffers = score_mod_other_buffers or ()
    mask_mod_other_buffers = mask_mod_other_buffers or ()

    def refuse(reason):
        return None, f"FlyDSL flex bwd {reason}"

    mask, reason = _mask_program(
        mask_graph, mask_mod_other_buffers, block_states, query, key
    )
    if reason:
        return None, reason
    mask_buffer_count = 0 if mask is None else mask.buffer_count
    device = query.get_device()
    if device is None or device.type != "cuda" or not _is_gfx950_device(device):
        return refuse("requires ROCm gfx950 and the FlyDSL runtime")
    if joint_outputs is None:
        if not is_trivial_score_graph(fw_subgraph.graph_module):
            return refuse("supports identity score_mod only")
        if score_mod_other_buffers:
            return refuse("does not support captured score_mod buffers")
    if mask_capture_tensors(mask_mod_other_buffers) and not mask_buffer_count:
        return refuse("does not support captured mask_mod buffers")
    score_mod_config, score_mod_tensors, reason = _get_score_mod_config(
        fw_subgraph, score_mod_other_buffers, query, mask_buffer_count
    )
    if score_mod_config is None:
        return refuse(f"unsupported score_mod: {reason}")
    has_score_mod = score_mod_config["HAS_SCORE_MOD"]
    if has_score_mod and (
        joint_outputs.captured_grads_compute or joint_outputs.mutated_grads
    ):
        return refuse("does not support gradients for captured tensors")
    if scale is None:
        return refuse("requires static shapes and scale")
    try:
        block_sizes = tuple(
            V.graph.sizevars.guard_int(size)
            for size in (sparse_q_block_size, sparse_kv_block_size)
        )
        scale_value, reason = _static_scale(scale, query, key)
        if scale_value is None:
            return refuse(reason)
        seq_q, seq_kv = _sym(query.get_size()[2]), _sym(key.get_size()[2])
        grads = _gradient_layouts(query, key, value, gradient_sources)
        specs = [
            _bhsd_spec(node, length)
            for node, length in zip(
                (query, key, value, out, grad_out),
                (seq_q, seq_kv, seq_kv, seq_q, seq_q),
            )
        ]
        specs += [
            _bhsd_spec(query, length, size, stride)
            for (size, stride), length in zip(grads, (seq_q, seq_kv, seq_kv))
        ]
        grad_logsumexp_shape = (
            None if grad_logsumexp is None else list(_syms(grad_logsumexp.get_size()))
        )
    except (AttributeError, TypeError, ValueError):
        return refuse("requires backed shapes and a static scale")
    reason = _sparse_block_size_reason(*block_sizes)
    if reason:
        return refuse(reason)
    if grad_logsumexp_shape is not None and grad_logsumexp_shape != list(
        specs[0].shape[:3]
    ):
        return refuse("requires grad_logsumexp shape [B, Hq, Sq]")
    if (
        kv_num_blocks is None
        or kv_indices is None
        or full_kv_num_blocks is None
        or full_kv_indices is None
    ):
        return refuse("requires complete forward BlockMask metadata")
    lists = (kv_num_blocks, kv_indices, full_kv_num_blocks, full_kv_indices)
    if any(node.get_device() != device for node in lists):
        return refuse("requires BlockMask metadata on the query device")
    try:
        list_specs = _specs(lists)
        score_mod_specs = _score_mod_capture_specs(score_mod_tensors)
    except (AttributeError, NotImplementedError, TypeError, ValueError):
        return refuse("requires static BlockMask shapes")
    options = flydsl_kernels.interface.BackwardOptions(
        scale=scale_value,
        dq_accum_fp32=bool(dq_accum_fp32),
        has_grad_logsumexp=grad_logsumexp is not None,
        block_mask_is_dense=bool(block_mask_is_dense),
        single_pass=bool(single_pass),
        dq_slot_limit=dq_slot_limit,
        target_limits=tuple(_target_limits(query)),
    )
    try:
        config, reason = flydsl_kernels.interface.backward_config(
            *specs,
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
        return refuse("requires backed shapes and a static scale")
    if config is None:
        return refuse(reason)
    return _FusedBackward(config, options, mask, has_score_mod), ""


def _gradient_layouts(query, key, value, sources=None):
    """(size, stride) of dQ, dK and dV for the kernels' Q, K and V: dense in
    the order of ``sources``, with dK and dV over the query batch."""
    batch, heads, seq_q, qk_dim = query.get_size()
    _, kv_heads, seq_kv, v_dim = value.get_size()
    sizes = (
        [batch, heads, seq_q, qk_dim],
        [batch, kv_heads, seq_kv, qk_dim],
        [batch, kv_heads, seq_kv, v_dim],
    )
    return [
        (size, infer_dense_strides(size, source.get_stride()))
        for size, source in zip(sizes, sources or (query, key, value), strict=True)
    ]


def _empty_gradient(source, size, *, dtype, device):
    return empty_strided(
        size=size,
        stride=infer_dense_strides(size, source.get_stride()),
        dtype=dtype,
        device=device,
    )


def _get_flydsl_split_backward_config(
    query,
    key,
    value,
    out,
    grad_out,
    *,
    fw_subgraph,
    mask_graph,
    mask_mod_other_buffers,
    block_mask,
    sparse_q_block_size,
    sparse_kv_block_size,
    block_mask_is_dense,
    trust_block_mask=False,
    scale,
) -> tuple[Any, str]:
    """The split dQ and dK/dV kernels' config (see
    ``flydsl.kernels.flex_attention.interface.split_backward_config``)."""
    if not _is_gfx950_device(query.get_device()):
        return None, "requires gfx950"
    if not is_trivial_score_graph(fw_subgraph.graph_module):
        return None, "takes no score_mod"
    try:
        seq_q, seq_kv = _sym(query.get_size()[2]), _sym(key.get_size()[2])
        specs = [
            _bhsd_spec(node, length)
            for node, length in zip(
                (query, key, value, out, grad_out),
                (seq_q, seq_kv, seq_kv, seq_q, seq_q),
            )
        ]
        block_sizes = tuple(
            V.graph.sizevars.guard_int(size)
            for size in (sparse_q_block_size, sparse_kv_block_size)
        )
        scale_value, reason = _static_scale(scale, query, key)
        if scale_value is None:
            return None, reason
        lists = None if block_mask_is_dense else _specs(block_mask)
    except (AttributeError, NotImplementedError, TypeError, ValueError):
        return None, "requires backed shapes"
    mask = None
    # Only a mask_mod without captures over 128x128 blocks can be causal.
    if lists is not None and not mask_mod_other_buffers and block_sizes == (128, 128):
        mask, _ = _mask_program(mask_graph, (), None, query, key)
    return flydsl_kernels.interface.split_backward_config(
        *specs,
        lists,
        scale=scale_value,
        mask=mask,
        block_mask_is_dense=block_mask_is_dense,
        trust_block_mask=trust_block_mask,
        target_limits=tuple(_target_limits(query)),
    )


def _require_aligned_rows(node):
    """``node``, copied to dense strides unless its head dim is unit-strided and
    its B/H/S strides keep every row 16-byte aligned."""
    stride = _get_supported_bhsd_stride(node)
    if stride is not None and all(
        V.graph.sizevars.statically_known_multiple_of(_expr(entry), 8)
        for entry in stride[:3]
    ):
        return node
    sizes = node.get_size()
    return ExternKernel.require_exact_strides(
        node, infer_dense_strides(sizes, node.get_stride())
    )


def _fits_slabs(nodes) -> bool:
    """Whether every (batch, head) slab of ``nodes`` spans less than 4 GiB."""
    for node in nodes:
        size, stride = node.get_size(), node.get_stride()
        slab = size[2] * stride[2] * torch._utils._element_size(node.get_dtype())
        if V.graph.sizevars.guard_or_true(sympy.Ge(slab, _MAX_SLAB_BYTES)):
            return False
    return True


def _split_backward_rows(out, grad_out, logsumexp, grad_logsumexp):
    """Contiguous FP32 [B, H, Sq] ``rowsum(dO * O) - dLSE * log2(e)`` and the
    forward's log2 LSE, as the split kernels take them."""
    f32 = torch.float32
    out, grad_out, logsumexp = (
        node if isinstance(node, TensorBox) else TensorBox(node)
        for node in (out, grad_out, logsumexp)
    )
    if grad_logsumexp is not None and not isinstance(grad_logsumexp, TensorBox):
        grad_logsumexp = TensorBox(grad_logsumexp)
    delta = lowerings[aten.sum](
        lowerings[aten.mul](to_dtype(grad_out, f32), to_dtype(out, f32)), [-1]
    )
    if grad_logsumexp is not None:
        delta = lowerings[aten.sub](
            delta,
            lowerings[aten.mul](to_dtype(grad_logsumexp, f32), 1 / math.log(2)),
        )
    lse = to_dtype(logsumexp, f32)
    return maybe_realize([ExternKernel.require_contiguous(t) for t in (lse, delta)])


def _create_flydsl_split_backward(
    query, key, value, out, logsumexp, grad_out, grad_logsumexp, config
):
    sources = (query, key, value)
    width = config.head_dim
    batch_size, num_heads, seq_len_q, _ = query.get_size()
    _, num_kv_heads, seq_len_kv, _ = value.get_size()
    device, dtype = query.get_device(), query.get_dtype()
    padded = [
        _require_aligned_rows(_pad_head_dim(node, width))
        for node in (query, key, value, grad_out)
    ]
    grad_query, grad_key, grad_value = (
        _empty_gradient(
            source, [batch_size, heads, length, width], dtype=dtype, device=device
        )
        for source, heads, length in (
            (padded[0], num_heads, seq_len_q),
            (padded[1], num_kv_heads, seq_len_kv),
            (padded[2], num_kv_heads, seq_len_kv),
        )
    )
    if not _fits_slabs((*padded, grad_query, grad_key, grad_value)):
        return None, "requires every (batch, head) slab to be smaller than 4 GiB"
    lse, delta = _split_backward_rows(out, grad_out, logsumexp, grad_logsumexp)
    query, key, value, grad_out = maybe_realize(padded)
    layout = FixedLayout(
        device=device,
        dtype=dtype,
        size=grad_query.get_size(),
        stride=[sympy.sympify(s) for s in grad_query.get_stride()],
    )
    input_nodes = [query, key, value, grad_out, lse, delta, grad_key, grad_value]
    choices: list[Any] = []
    error = flex_flydsl_split_backward_template.maybe_append_choice(
        choices,
        input_nodes=input_nodes,
        layout=layout,
        mutated_inputs=[grad_key, grad_value],
        BUILD_ARGS=config.build_args,
        WINDOW_LEFT=config.window_left,
        SM_SCALE=config.scale,
    )
    if not choices:
        raise RuntimeError(
            f"FlyDSL split backward template failed: {error}. Use "
            "BACKEND='TRITON' for this flex_attention call."
        )
    grad_query, _ = autotune_select_algorithm(
        "flex_flydsl_attention_backward",
        choices,
        input_nodes,
        layout,
        return_multi_template=False,
    )
    grad_query, grad_key, grad_value = (
        _unpad_gradient(grad, source, V.graph.sizevars.guard_int(source.get_size()[-1]))
        for grad, source in zip((grad_query, grad_key, grad_value), sources)
    )
    return (grad_query, grad_key, grad_value, tuple()), ""


def create_flydsl_flex_attention_backward_kernel(
    query: TensorBox,
    key: TensorBox,
    value: TensorBox,
    out: TensorBox,
    logsumexp: TensorBox,
    grad_out: TensorBox,
    grad_logsumexp: TensorBox | None,
    scale: float,
    sparse_q_block_size: int,
    sparse_kv_block_size: int,
    fw_subgraph: Subgraph | None = None,
    mask_graph: Subgraph | None = None,
    score_mod_other_buffers: list[TensorBox] | None = None,
    mask_mod_other_buffers: list[TensorBox] | None = None,
    kv_num_blocks: TensorBox | None = None,
    kv_indices: TensorBox | None = None,
    full_kv_num_blocks: TensorBox | None = None,
    full_kv_indices: TensorBox | None = None,
    dq_accum_fp32: bool = True,
    fw_subgraph_buffer: Any = None,
    joint_outputs: Any = None,
    single_pass: bool = False,
    dq_slot_limit: int | None = None,
    split_backward: bool | None = None,
) -> tuple[TensorBox | ShapeAsConstantBuffer, TensorBox, TensorBox, tuple] | None:
    """Create a FlyDSL backward kernel, or return None for Triton fallback.
    ``split_backward`` takes the split dQ and dK/dV kernels where they apply."""
    unavailable = flydsl_kernels.unavailable_reason()
    if unavailable:
        _record_backward_fallback(f"FlyDSL runtime is unavailable: {unavailable}")
        return None
    if fw_subgraph is None or mask_graph is None:
        raise AssertionError("FlyDSL backward requires the original mod graphs")

    block_mask_is_dense = is_noop_block_mask(
        kv_num_blocks,
        full_kv_num_blocks,
        (sparse_q_block_size, sparse_kv_block_size),
        mask_graph,
    )
    reason = _early_fallback_reason(
        query,
        key,
        value,
        fw_subgraph,
        joint_outputs,
        kv_num_blocks,
        dq_accum_fp32=dq_accum_fp32,
        block_mask_is_dense=block_mask_is_dense,
        out=out,
        grad_out=grad_out,
        grad_logsumexp=grad_logsumexp,
        sparse_block_sizes=(sparse_q_block_size, sparse_kv_block_size),
        fw_subgraph_buffer=fw_subgraph_buffer,
        check_dq_workspace=split_backward is False,
    )
    if reason:
        _record_backward_fallback(reason)
        return None
    unfilled_metadata = block_mask_is_dense and not mask_mod_other_buffers
    if block_mask_is_dense:
        (
            kv_num_blocks,
            kv_indices,
            full_kv_num_blocks,
            full_kv_indices,
        ) = (
            _unfilled_dense_metadata(query, key)
            if unfilled_metadata
            else _create_dense_metadata(query, key)
        )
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
        out,
        logsumexp,
        grad_out,
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
    ) = maybe_realize(
        [
            query,
            key,
            value,
            out,
            logsumexp,
            grad_out,
            kv_num_blocks,
            kv_indices,
            full_kv_num_blocks,
            full_kv_indices,
        ]
    )
    if split_backward is not False:
        split_config, reason = _get_flydsl_split_backward_config(
            query,
            key,
            value,
            out,
            grad_out,
            fw_subgraph=fw_subgraph,
            mask_graph=mask_graph,
            mask_mod_other_buffers=mask_mod_other_buffers,
            block_mask=(kv_num_blocks, kv_indices, full_kv_num_blocks, full_kv_indices),
            sparse_q_block_size=sparse_q_block_size,
            sparse_kv_block_size=sparse_kv_block_size,
            block_mask_is_dense=block_mask_is_dense,
            trust_block_mask=split_backward is True,
            scale=scale,
        )
        if split_config is not None:
            result, reason = _create_flydsl_split_backward(
                query,
                key,
                value,
                out,
                logsumexp,
                grad_out,
                grad_logsumexp,
                split_config,
            )
            if result is not None:
                return result
        (perf_hint_log.info if split_backward else perf_hint_log.debug)(
            "FlyDSL split flex attention backward not used: %s", reason
        )
    gradient_sources = (query, key, value)
    qk_dim, v_dim = (
        V.graph.sizevars.guard_int(node.get_size()[-1]) for node in (query, value)
    )
    padded_dims = kernel_head_dims(qk_dim, v_dim)
    if padded_dims is not None:
        query, key = (_pad_head_dim(node, padded_dims[0]) for node in (query, key))
        value, out, grad_out = (
            _pad_head_dim(node, padded_dims[1]) for node in (value, out, grad_out)
        )
    # Inputs and captures are frozen only once the config accepts them, so a
    # later fallback leaves Triton their layout freedom; the padded and tiled
    # copies it leaves unused are dead code. Shape guards the check adds stay.
    query, out, grad_out = (
        _require_bhsd_stride(node, freeze=False) for node in (query, out, grad_out)
    )
    key, value = (
        _require_bhsd_stride(node, broadcast_batch=True, freeze=False)
        for node in (key, value)
    )
    (
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
        sparse_q_block_size,
        sparse_kv_block_size,
        block_states,
    ) = _prepare_block_mask(
        query,
        key,
        (kv_num_blocks, kv_indices, full_kv_num_blocks, full_kv_indices),
        sparse_q_block_size,
        sparse_kv_block_size,
        merge_decode_heads=False,
    )
    capture_count = len(score_mod_other_buffers or ())
    score_mod_other_buffers, mask_mod_other_buffers, block_states = _prepare_captures(
        score_mod_other_buffers,
        mask_mod_other_buffers,
        block_states,
        query.get_device(),
        subgraph=fw_subgraph,
        mask_graph=mask_graph,
        attention_sizes=(query.get_size()[0], query.get_size()[2], key.get_size()[2]),
        freeze=False,
    )

    choice, reason = _get_flydsl_flex_attention_backward_config(
        fw_subgraph,
        mask_graph,
        query,
        key=key,
        value=value,
        out=out,
        grad_out=grad_out,
        grad_logsumexp=grad_logsumexp,
        score_mod_other_buffers=score_mod_other_buffers,
        mask_mod_other_buffers=mask_mod_other_buffers,
        kv_num_blocks=kv_num_blocks,
        kv_indices=kv_indices,
        full_kv_num_blocks=full_kv_num_blocks,
        full_kv_indices=full_kv_indices,
        scale=scale,
        sparse_q_block_size=sparse_q_block_size,
        sparse_kv_block_size=sparse_kv_block_size,
        dq_accum_fp32=dq_accum_fp32,
        block_mask_is_dense=block_mask_is_dense,
        joint_outputs=joint_outputs,
        block_states=block_states,
        single_pass=single_pass,
        dq_slot_limit=dq_slot_limit,
        gradient_sources=gradient_sources,
    )
    if choice is None:
        _record_backward_fallback(reason)
        return None
    batch_size, num_heads, seq_len_q, head_dim = query.get_size()
    device = query.get_device()
    dtype = query.get_dtype()
    if device is None:
        raise AssertionError("Device must not be None")
    # With one K/V batch, dK/dV hold one partial per query batch until summed.
    grad_query, grad_key, grad_value = (
        empty_strided(size=size, stride=stride, dtype=dtype, device=device)
        for size, stride in _gradient_layouts(query, key, value, gradient_sources)
    )
    config = choice.config
    if (
        unfilled_metadata
        and config.mask_traversal != flydsl_kernels.bwd_utils.MASK_TRAVERSAL_UNMASKED
    ):
        raise AssertionError("FlyDSL backward would read unfilled block lists")
    freeze_irnodes(
        (
            query,
            key,
            value,
            out,
            grad_out,
            kv_num_blocks,
            kv_indices,
            full_kv_num_blocks,
            full_kv_indices,
            *score_mod_other_buffers,
            *mask_mod_other_buffers,
        )
    )
    input_nodes: list[TensorBox] = [
        query,
        key,
        value,
        out,
        grad_out,
        logsumexp,
        grad_key,
        grad_value,
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
    ]
    mutated_inputs = [grad_key, grad_value]
    if grad_logsumexp is not None:
        # The kernels overwrite delta, which starts as the LSE gradient in the
        # padded delta layout, so pass a copy with zeros for rows past Sq.
        seq_q_expr = _size_expr(seq_len_q)
        padded = _ceil_div(seq_q_expr, _METADATA_BLOCK_SIZE) * _METADATA_BLOCK_SIZE
        delta = constant_pad_nd(
            to_dtype(grad_logsumexp, torch.float32, copy=True),
            [0, padded - seq_q_expr],
        )
        delta = view(delta, [_size_expr(batch_size) * num_heads * padded])
        (delta,) = maybe_realize([ExternKernel.require_contiguous(delta)])
        input_nodes.append(delta)
        mutated_inputs.append(delta)
    mask_buffer_count = 0 if choice.mask is None else choice.mask.buffer_count
    mod_inputs, mod_kwargs, reason = _mod_inputs(
        mask_buffer_count=mask_buffer_count,
        has_score_mod=choice.has_score_mod,
        capture_table=config.capture_table,
        query=query,
        key=key,
        subgraph=fw_subgraph,
        subgraph_buffer=None if joint_outputs is None else fw_subgraph_buffer,
        score_mod_other_buffers=score_mod_other_buffers,
        mask_mod_other_buffers=mask_mod_other_buffers,
        block_states=block_states,
    )
    if mod_inputs is None:
        raise AssertionError(f"FlyDSL backward {reason}")
    input_nodes.extend(mod_inputs)
    if mod_kwargs:
        mod_kwargs["subgraphs"].append(joint_outputs.grad_input)
    output_layout = FixedLayout(
        device=device,
        dtype=dtype,
        size=[batch_size, num_heads, seq_len_q, head_dim],
        stride=[sympy.sympify(s) for s in grad_query.get_stride()],
    )
    choices: list[Any] = []
    error = flex_flydsl_backward_template.maybe_append_choice(
        choices,
        input_nodes=input_nodes,
        layout=output_layout,
        mutated_inputs=mutated_inputs,
        **mod_kwargs,
        OPTIONS=dataclasses.asdict(choice.options),
        MASK=None if choice.mask is None else dataclasses.astuple(choice.mask),
        RUNTIME=config.runtime,
        HAS_SCORE_MOD=choice.has_score_mod,
        HAS_DLSE=grad_logsumexp is not None,
        MASK_BUFFER_COUNT=mask_buffer_count,
        SCORE_MOD_BUFFER_COUNT=len(mod_inputs) - mask_buffer_count,
    )
    if not choices:
        raise RuntimeError(
            "BACKEND='FLYDSL' but the FlyDSL flex backward could not be "
            f"generated: {error}. Use BACKEND='TRITON' for this flex_attention call."
        )

    template_output, _ = autotune_select_algorithm(
        "flex_flydsl_attention_backward",
        choices,
        input_nodes,
        output_layout,
        input_gen_fns={
            8: create_num_blocks_fake_generator(kv_indices),
            9: create_indices_fake,
            10: create_num_blocks_fake_generator(full_kv_indices),
            11: create_indices_fake,
        },
        return_multi_template=False,
    )
    widths = (qk_dim, qk_dim, v_dim)
    template_output = _unpad_gradient(template_output, gradient_sources[0], widths[0])
    batch = _sym(batch_size)
    if _sym(key.get_size()[0]) != batch:
        grad_key, grad_value = (
            _sum_query_batches(_unpad_head_dim(grad, width), batch)
            for grad, width in zip((grad_key, grad_value), widths[1:])
        )
    else:
        grad_key, grad_value = (
            _unpad_gradient(grad, source, width)
            for grad, source, width in zip(
                (grad_key, grad_value), gradient_sources[1:], widths[1:]
            )
        )
    # Captures that need gradients fall back to Triton.
    captured_grads = (None,) * capture_count
    return (template_output, grad_key, grad_value, captured_grads)


def _unfilled_dense_metadata(query, key):
    """Dense block lists of the right shapes but unwritten: an unmasked
    traversal reads only their extents, so no kernels fill them."""
    num_q_blocks, num_kv_blocks = (
        _ceil_div(_size_expr(node.get_size()[2]), _METADATA_BLOCK_SIZE)
        for node in (query, key)
    )
    shape = [1, 1, num_q_blocks]
    return tuple(
        empty_strided(size, None, dtype=torch.int32, device=query.get_device())
        for size in (shape, [*shape, 1], shape, [*shape, num_kv_blocks])
    )


def _unpad_gradient(grad, source, width):
    size = [*grad.get_size()[:-1], width]
    return _unpad_head_dim(grad, width, infer_dense_strides(size, source.get_stride()))


def _sum_query_batches(grad, batch_size):
    """Reduce per-query-batch dK/dV partials to the single K/V batch."""
    if not isinstance(batch_size, int) or batch_size > _MAX_UNROLLED_BATCH_SUM:
        return lowerings[aten.sum](grad, axis=0, keepdims=True)
    load = grad.make_loader()

    def inner_fn(index):
        _, *rest = index
        total = ops.to_dtype(load([0, *rest]), torch.float32)
        for batch in range(1, batch_size):
            total = ops.add(total, ops.to_dtype(load([batch, *rest]), torch.float32))
        return ops.to_dtype(total, grad.get_dtype())

    return Pointwise.create(
        device=grad.get_device(),
        dtype=grad.get_dtype(),
        inner_fn=inner_fn,
        ranges=[1, *grad.get_size()[1:]],
    )
