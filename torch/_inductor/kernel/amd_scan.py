from __future__ import annotations

import sympy

import torch

from .. import config, ir
from ..codegen.common import BackendFeature
from ..runtime.hints import amd_scan_parameters, DeviceProperties
from ..select_algorithm import TritonTemplate
from ..utils import triton_type
from ..virtualized import V


def _scan_grid(m, n, meta):
    return ((n + meta["B"] - 1) // meta["B"], m, 1)


def _totals_grid(m, chunks, meta):
    return (chunks, m, 1)


totals_template = TritonTemplate(
    name="amd_two_pass_scan_totals",
    grid=_totals_grid,
    source=r"""
{{def_kernel("X")}}
    row = tl.program_id(1).to(INDEX_DTYPE)
    chunk = tl.program_id(0).to(INDEX_DTYPE)
    n = {{size("X", 1)}}
    i = chunk * B + tl.arange(0, B)
    v = tl.load(X + row * {{stride("X", 0)}} + i * {{stride("X", 1)}}, i < n, other=0).to(ACC_TYPE)
    total = tl.sum(v, 0)
    {{store_output(("row", "chunk"), "total", "True", val_shape=())}}
""",
)
scan_template = TritonTemplate(
    name="amd_two_pass_scan_output",
    grid=_scan_grid,
    source=r"""
{{def_kernel("X", "T")}}
    row = tl.program_id(1).to(INDEX_DTYPE)
    chunk = tl.program_id(0).to(INDEX_DTYPE)
    n = {{size("X", 1)}}
    k = {{size("T", 1)}}
    i = chunk * B + tl.arange(0, B)
    v = tl.load(X + row * {{stride("X", 0)}} + i * {{stride("X", 1)}}, i < n, other=0).to(ACC_TYPE)
    local = tl.cumsum(v, 0)
    j = tl.arange(0, KB)
    carry = tl.sum(tl.load(T + row * k + j, j < chunk, other=0), 0)
    result = (local + carry).to(OUT_TYPE)
    {{store_output(("row", "i"), "result", "i < n", val_shape=("B",))}}
""",
)


def _scan_accumulator(
    input_dtype: torch.dtype, output_dtype: torch.dtype, width: int, automatic: bool
) -> torch.dtype | None:
    if input_dtype in (
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        if output_dtype in (torch.int32, torch.int64):
            return output_dtype
        if output_dtype == torch.float32:
            # The bound covers every possible partial sum, including mixed signs.
            bound = 1
            if input_dtype != torch.bool:
                limits = torch.iinfo(input_dtype)
                bound = max(-limits.min, limits.max)
            if width * bound <= 2**24:
                return torch.float32
    elif (
        not automatic
        and input_dtype in (torch.float16, torch.bfloat16, torch.float32)
        and output_dtype == torch.float32
    ):
        return torch.float64 if config.triton.amd_two_pass_scan_fp64 else torch.float32
    return None


def two_pass_scan(
    x: ir.TensorBox, axis: int | None, dtype: torch.dtype | None
) -> ir.TensorBox | None:
    device = x.get_device()
    automatic = config.triton.amd_two_pass_scan is None
    shape = x.get_size()
    input_dtype = x.get_dtype()
    if (
        device is None
        or device.type != "cuda"
        or totals_template.template is None
        or not V.graph.has_feature(device, BackendFeature.TRITON_TEMPLATES)
        or config.batch_invariant
        or config.deterministic
        or torch.are_deterministic_algorithms_enabled()
        or config.cuda_backend != "triton"
        or not shape
        or axis not in (-1, len(shape) - 1)
        or not all(isinstance(n, sympy.Integer) for n in shape)
        or (automatic and input_dtype.is_floating_point)
        or (len(shape) != 2 and not ir.is_contiguous_storage_and_layout(x))
    ):
        return None
    m, n = sympy.prod(shape[:-1]), shape[-1]
    output_dtype = dtype or input_dtype
    acc_dtype = _scan_accumulator(input_dtype, output_dtype, int(n), automatic)
    if acc_dtype is None:
        return None
    props = DeviceProperties.create(device)
    if automatic and (
        str(props.cc) != "gfx950"
        or torch.cuda.get_device_name(device) != "AMD Instinct MI355X"
    ):
        return None
    parameters = amd_scan_parameters(props, int(m), int(n))
    if parameters is None:
        return None
    block, warps = parameters
    chunks = (int(n) + block - 1) // block
    if automatic and (
        chunks > 2 * props.multi_processor_count
        or int(m) * chunks > 128 * props.multi_processor_count
    ):
        # Limit the number of preceding totals read by each output program
        # and the total scratch storage on the validated architecture.
        return None
    if automatic and ir.is_storage_and_layout(x) and x.get_stride()[-1] == 0:
        # The stock scan hoists a broadcast input load out of its loop.
        return None
    if isinstance(x.data, ir.BaseView) and not isinstance(x.data, ir.ReinterpretView):
        # The templates address storage by stride. Lazy views can have a reindexer.
        return None
    acc_type = triton_type(acc_dtype)
    if len(shape) != 2:
        x = ir.TensorBox(ir.View.create(x.data, [m, n]))
    x.realize()
    totals = totals_template.generate(
        input_nodes=(x,),
        layout=ir.FixedLayout(device, acc_dtype, [m, sympy.Integer(chunks)]),
        num_stages=1,
        num_warps=warps,
        B=block,
        ACC_TYPE=acc_type,
    ).output_node()
    totals.realize()
    result = scan_template.generate(
        input_nodes=(x, totals),
        layout=ir.FixedLayout(device, output_dtype, [m, n]),
        num_stages=1,
        num_warps=warps,
        B=block,
        ACC_TYPE=acc_type,
        OUT_TYPE=triton_type(output_dtype),
        KB=1 << (chunks - 1).bit_length(),
    ).output_node()
    if len(shape) != 2:
        return ir.TensorBox(ir.View.create(result.data, shape))
    return result
