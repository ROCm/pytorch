# Owner(s): ["module: inductor"]

import contextlib
import copy
import functools
import inspect
import itertools
import math
import operator
import pickle
import re
import sys
import unittest
import warnings
from types import SimpleNamespace
from unittest import mock

import sympy

import torch


try:
    import flykernels.flex_attention  # noqa: F401
except ImportError:
    if __name__ == "__main__":
        sys.exit(0)
    raise unittest.SkipTest("requires flykernels.flex_attention")  # noqa: B904

from torch._dynamo.testing import CompileCounterWithBackend
from torch._dynamo.utils import counters
from torch._inductor.codegen.flydsl import flydsl_utils
from torch._inductor.kernel.flex import (
    flex_flydsl_attention,
    flex_flydsl_backward,
    flydsl_kernels,
)
from torch._inductor.kernel.flex.flex_flydsl_attention import (
    _get_supported_bhsd_stride,
    _specs,
    flex_flydsl_dualwave_forward_template,
    flex_flydsl_forward_template,
    maybe_append_flydsl_forward_choice,
)
from torch._inductor.kernel.flex.flex_flydsl_backward import (
    _get_flydsl_flex_attention_backward_config,
)
from torch._inductor.kernel.flex.flex_flydsl_mask import lower_flydsl_mask_graph
from torch._inductor.test_case import TestCase
from torch._inductor.utils import run_and_get_code
from torch._inductor.virtualized import V
from torch.fx.experimental.proxy_tensor import make_fx
from torch.nn.attention.flex_attention import (
    _LARGE_SPARSE_BLOCK_SIZE,
    and_masks,
    AuxRequest,
    BlockMask,
    create_block_mask,
    flex_attention,
    noop_mask,
)
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    largeTensorTest,
)
from torch.testing._internal.common_utils import (
    DeterministicGuard,
    instantiate_parametrized_tests,
    parametrize,
    slowTest,
    subtest,
)


class _FakeNode:
    def __init__(self, size, stride, dtype=torch.bfloat16, numel=None, device="cuda"):
        self._device = (
            torch.device(device, 0) if device == "cuda" else torch.device(device)
        )
        self._size = list(size)
        self._stride = list(stride)
        self._dtype = dtype
        self._numel = int(torch.tensor(size).prod().item()) if numel is None else numel

    def get_size(self):
        return self._size

    def get_stride(self):
        return self._stride

    def get_dtype(self):
        return self._dtype

    def get_device(self):
        return self._device

    def get_numel(self):
        return self._numel

    def maybe_get_name(self):
        return None


def _contiguous_stride(size):
    stride = [1] * len(size)
    for index in range(len(size) - 2, -1, -1):
        stride[index] = stride[index + 1] * size[index + 1]
    return stride


class _FakeGraph(SimpleNamespace):
    """A graph handler stand-in that, like a real one, can be weakly referenced
    and hashed."""

    __hash__ = object.__hash__


def _fake_graph():
    return _FakeGraph(
        sizevars=SimpleNamespace(
            guard_int=lambda value: int(value),
            shape_env=None,
        )
    )


def _supported_fake_forward_inputs(
    *,
    q_size=(1, 64, 512, 128),
    k_size=(1, 4, 1024, 128),
    v_size=None,
    mask_heads=1,
    index_width=8,
    dtype=torch.bfloat16,
    mask_fn=lambda b, h, q, kv: q + 512 >= kv,
):
    v_size = k_size if v_size is None else v_size
    stats_size = q_size[:3]
    mask_counts_size = [1, mask_heads, -(-q_size[2] // 128)]
    mask_indices_size = [*mask_counts_size, index_width]

    def node(size, node_dtype=dtype):
        return _FakeNode(size, _contiguous_stride(size), node_dtype)

    return {
        "query": node(q_size),
        "key": node(k_size),
        "value": node(v_size),
        "logsumexp": node(stats_size, torch.float32),
        "max_scores": node(stats_size, torch.float32),
        "kv_num_blocks": node(mask_counts_size, torch.int32),
        "kv_indices": node(mask_indices_size, torch.int32),
        "full_kv_num_blocks": node(mask_counts_size, torch.int32),
        "full_kv_indices": node(mask_indices_size, torch.int32),
        "subgraph": SimpleNamespace(
            graph_module=torch.fx.symbolic_trace(lambda score, b, h, q, kv: score)
        ),
        "mask_graph": SimpleNamespace(graph_module=torch.fx.symbolic_trace(mask_fn)),
        "score_mod_other_buffers": [],
        "mask_mod_other_buffers": [],
        "scale": q_size[-1] ** -0.5,
        "sparse_q_block_size": 128,
        "sparse_kv_block_size": 128,
    }


def _supported_fake_backward_inputs(
    *,
    q_size=(1, 2, 256, 128),
    k_size=None,
    v_dim=128,
    mask_heads=1,
    dtype=torch.bfloat16,
    mask_fn=lambda b, h, q, kv: q >= kv,
):
    k_size = q_size if k_size is None else k_size
    inputs = _supported_fake_forward_inputs(
        q_size=q_size,
        k_size=k_size,
        v_size=(*k_size[:3], v_dim),
        mask_heads=mask_heads,
        index_width=-(-k_size[2] // 128),
        dtype=dtype,
        mask_fn=mask_fn,
    )
    output_shape = (*q_size[:3], v_dim)
    inputs["fw_subgraph"] = inputs.pop("subgraph")
    inputs.pop("logsumexp")
    inputs.pop("max_scores")
    inputs.update(
        out=_FakeNode(output_shape, _contiguous_stride(output_shape), dtype),
        grad_out=_FakeNode(output_shape, _contiguous_stride(output_shape), dtype),
        grad_logsumexp=None,
    )
    return inputs


class _TensorIndexMode(torch.overrides.TorchFunctionMode):
    """Trace ``capture[index]`` with 0-d index tensors to aten.index, as Dynamo does."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.__getitem__:
            index = args[1] if isinstance(args[1], tuple) else (args[1],)
            if all(isinstance(item, torch.Tensor) for item in index):
                return torch.ops.aten.index.Tensor(args[0], list(index))
        return func(*args, **(kwargs or {}))


def _mask_graph(fn, *captures):
    indices = tuple(torch.tensor(0, dtype=torch.int32) for _ in range(4))
    with _TensorIndexMode():
        return make_fx(fn)(*indices, *captures)


def _attention_grads_fp64(query, key, value, grad_output, mask_mod):
    """Eager fp64 (dQ, dK, dV) for small shapes; GQA by repeating K/V heads."""
    group = query.size(1) // key.size(1)
    q, k, v, do = (t.detach().double() for t in (query, key, value, grad_output))
    k = k.repeat_interleave(group, dim=1).requires_grad_()
    v = v.repeat_interleave(group, dim=1).requires_grad_()
    q = q.requires_grad_()
    batch, heads, seq_q, _ = q.shape
    seq_kv = k.size(2)
    index = [
        torch.arange(n, device=q.device).view(*shape)
        for n, shape in (
            (batch, (-1, 1, 1, 1)),
            (heads, (1, -1, 1, 1)),
            (seq_q, (1, 1, -1, 1)),
            (seq_kv, (1, 1, 1, -1)),
        )
    ]
    allowed = torch.broadcast_to(mask_mod(*index), (batch, heads, seq_q, seq_kv))
    scores = (q @ k.transpose(-2, -1)) * q.size(-1) ** -0.5
    probability = scores.masked_fill(~allowed, -float("inf")).softmax(-1)
    # Rows without a key give zero output and gradients, as in flex attention.
    probability = torch.where(allowed.any(-1, keepdim=True), probability, 0)
    (probability @ v).backward(do)
    shape = (batch, heads // group, group)
    return (
        q.grad,
        k.grad.view(*shape, seq_kv, -1).sum(2),
        v.grad.view(*shape, seq_kv, -1).sum(2),
    )


def _has_gfx950_flydsl():
    return (
        torch.cuda.is_available()
        and torch.version.hip is not None
        and getattr(
            torch.cuda.get_device_properties(0),
            "gcnArchName",
            "",
        ).split(":", 1)[0]
        == "gfx950"
        and flydsl_utils.runtime_available()
    )


def _forward_choice(inputs, graph=None, **kwargs):
    """``(config, template kwargs, reason)`` of offering the forward."""
    choices = []
    appends = [
        mock.patch.object(
            template,
            "maybe_append_choice",
            side_effect=lambda choices, **_: choices.append(None),
        )
        for template in (
            flex_flydsl_forward_template,
            flex_flydsl_dualwave_forward_template,
        )
    ]
    with (
        V.set_graph_handler(_fake_graph() if graph is None else graph),
        _as_gfx950(),
        appends[0] as append,
        appends[1] as dualwave_append,
    ):
        config, reason = maybe_append_flydsl_forward_choice(
            choices, layout=mock.Mock(), **inputs, **kwargs
        )
    called = append if append.called else dualwave_append
    return config, called.call_args.kwargs if called.called else None, reason


def _fake_choice_result(inputs, graph=None):
    """``(config, reason)`` of offering the main forward."""
    config, _, reason = _forward_choice(inputs, graph)
    return config, reason


# The generated forward names the variant it runs.
_FUSED_FORWARD = "'variant': 'fused'"
_DUALWAVE_FORWARD = "'variant': 'dualwave'"
_FUSED_BACKWARD = "_backward = Backward("


@contextlib.contextmanager
def _forward_configs():
    """Collect the ``ForwardConfig`` of each FlyDSL forward launch."""
    configs = []
    config = flydsl_kernels.interface.Forward.config

    def spy(self, *args):
        configs.append(config(self, *args))
        return configs[-1]

    with mock.patch.object(flydsl_kernels.interface.Forward, "config", spy):
        yield configs


def _offer_forward_variants(*variants):
    """Patch the lowering to offer only the forward ``variants``; a dropped
    main forward still counts as offered."""
    offer = flex_flydsl_attention.maybe_append_flydsl_forward_choice

    def maybe_offer(choices, **kwargs):
        if kwargs.get("variant", "fused") in variants:
            return offer(choices, **kwargs)
        return (None, "") if kwargs["variant"] == "dualwave" else (object(), "")

    return mock.patch.object(
        flex_flydsl_attention,
        "maybe_append_flydsl_forward_choice",
        side_effect=maybe_offer,
    )


def _random_block_lists(generator, batch, heads, q_blocks, kv_blocks, garbage=-7):
    """Disjoint, unordered full/partial lists with garbage past each count."""
    shape = (batch, heads, q_blocks)
    counts = torch.zeros(shape, dtype=torch.int32)
    full_counts = torch.zeros_like(counts)
    indices = torch.full((*shape, kv_blocks), garbage, dtype=torch.int32)
    full_indices = torch.full_like(indices, garbage)
    for b, h, q in torch.cartesian_prod(*(torch.arange(n) for n in shape)).tolist():
        order = torch.randperm(kv_blocks, generator=generator)
        listed = int(torch.randint(0, kv_blocks + 1, (), generator=generator))
        num_full = int(torch.randint(0, listed + 1, (), generator=generator))
        full_counts[b, h, q] = num_full
        counts[b, h, q] = listed - num_full
        full_indices[b, h, q, :num_full] = order[:num_full]
        indices[b, h, q, : listed - num_full] = order[num_full:listed]
    return counts, indices, full_counts, full_indices


def _sorted_block_lists(lists):
    """``lists`` with the listed blocks of each row in ascending order. Triton
    can mis-mask a block that extends past Sk unless it is last in its row."""
    sorted_lists = []
    for counts, indices in (lists[:2], lists[2:]):
        listed = torch.arange(indices.size(-1)) < counts[..., None]
        last = torch.iinfo(indices.dtype).max
        ordered = torch.where(listed, indices, last).sort(-1).values
        sorted_lists += [counts, torch.where(listed, ordered, 0)]
    return sorted_lists


def _triton_tile_options(block_sizes):
    """Triton flex tiles that divide BlockMask ``block_sizes`` its defaults do
    not fit."""
    if all(
        size >= 16 and (size & (size - 1) == 0 or size % 128 == 0)
        for size in block_sizes
    ):
        return {}
    common = math.gcd(*block_sizes)
    tile = min(16, common & -common)
    names = ("BLOCK_M", "BLOCK_N", "BLOCK_M1", "BLOCK_N1", "BLOCK_M2", "BLOCK_N2")
    return dict.fromkeys(names, tile)


def _dynamic_case(
    shapes,
    mask=None,
    score_mod=False,
    graphs=1,
    heads=(4, 2),
    dtype=torch.bfloat16,
    qk_dim=128,
    v_dim=128,
):
    return (
        *heads,
        shapes,
        mask,
        score_mod,
        graphs,
        dtype,
        qk_dim,
        v_dim,
    )


_PREFILLS = [(3, 1000, 1500), (5, 600, 900)]
# (Q heads, KV heads, (B, Sq, Sk) calls, mask, score_mod, compiled graphs,
# dtype, QK head dim, V head dim).
# Kernel choices only change between decode and prefill.
_DYNAMIC_SHAPE_CASES = {
    "ragged_gqa": _dynamic_case([*_PREFILLS, (4, 300, 2001)]),
    # Prefills of Sk <= 1024 and at most 48 CTAs take two-wave owners on any
    # part with more than 24 CUs.
    "decode_prefill": _dynamic_case(
        [(3, 4, 900), (5, 7, 1300), (3, 200, 900), (2, 250, 1000)],
        "causal",
        graphs=2,
        heads=(8, 2),
    ),
    "score_mod_reads_kv_len": _dynamic_case(_PREFILLS, score_mod="tail"),
    # A computed capture index takes the negative-index wrap.
    "relative_bias": _dynamic_case(_PREFILLS, "causal", score_mod="relative"),
    "captures": _dynamic_case(_PREFILLS, "document", score_mod=True),
    # Captures sized by Sk and (Sq, Sk) are read with their runtime extents and
    # wrapped by the runtime Sk.
    "sequence_captures": _dynamic_case(_PREFILLS, "causal", score_mod="sequence"),
    "sequence_mask_captures": _dynamic_case(_PREFILLS, "sequence"),
    "unaligned_decode": _dynamic_case(
        [(3, 4, 900), (5, 7, 1300)], "causal_24x192", heads=(8, 2)
    ),
    "kv_batch_1": _dynamic_case(_PREFILLS, "kv_batch_1"),
    # 512 CTAs of 256 rows and 16 to 32 KV blocks take the paired prefill.
    "paired": _dynamic_case(
        [(2, 2048, 2048), (4, 1024, 3072)], "causal", heads=(32, 8)
    ),
    # Four document captures, the 64x64 block states and a score_mod capture.
    "capture_table": _dynamic_case(_PREFILLS, "documents_64", score_mod=True),
    # The causal dual-wave forward with Sk % 128 below 64.
    "dualwave_tail": _dynamic_case(
        [(3, 1000, 1050), (2, 700, 1960)], "dualwave_causal", heads=(8, 2)
    ),
}


_DYNAMIC_BLOCK_SIZES = {
    "documents_64": 64,
    "causal_24x192": (24, 192),
}


def _dynamic_shape_runs(case, device, backend, dynamic, score_mods=None):
    """Outputs and Q/K/V gradients of each shape through one compiled callable,
    and the generated code.

    A ``None`` backend runs eagerly in fp64.  Appends the score_mod to
    ``score_mods``.
    """
    (
        q_heads,
        kv_heads,
        shapes,
        mask,
        use_score_mod,
        _,
        dtype,
        qk_dim,
        v_dim,
    ) = _DYNAMIC_SHAPE_CASES[case]
    documents = (torch.arange(4096, device=device) * 7 // 900).to(torch.int32)
    d0, d1, d2, d3 = (
        (torch.arange(4096, device=device) * 7 // length).to(torch.int32)
        for length in (500, 700, 900, 1100)
    )
    bias = torch.linspace(-0.5, 0.5, q_heads, device=device)
    relative = torch.linspace(-1.0, 1.0, q_heads * 8191, device=device).view(
        q_heads, 8191
    )
    mask_mods = {
        "causal": lambda b, h, q, kv: q >= kv,
        "causal_24x192": lambda b, h, q, kv: q >= kv,
        "document": lambda b, h, q, kv: documents[q] == documents[kv],
        "documents_64": lambda b, h, q, kv: (
            ((d0[q] == d0[kv]) | (d1[q] == d1[kv]))
            & ((d2[q] == d2[kv]) | (d3[q] == d3[kv]))
        ),
        "kv_batch_1": lambda b, h, q, kv: kv >= 0,
        "dualwave_causal": lambda b, h, q, kv: q >= kv,
    }
    dualwave = mask == "dualwave_causal"

    def score_mod(score, b, h, q, kv):
        return score + bias[h]

    if score_mods is not None:
        score_mods.append(score_mod if use_score_mod is True else None)

    block_size = _DYNAMIC_BLOCK_SIZES.get(mask, 128)
    kernel_options = None if backend is None else {"BACKEND": backend}
    if backend == "TRITON" and isinstance(block_size, tuple):
        kernel_options.update(_triton_tile_options(block_size))
    patches = []
    if dualwave and backend == "FLYDSL":
        # Offer only the dual-wave candidate.
        kernel_options["FLYDSL_DUALWAVE_CAUSAL"] = True
        patches = [
            torch._inductor.config.patch(flydsl_enable_autotuning=True),
            _offer_forward_variants("dualwave"),
        ]

    def attention(q, k, v, block_mask, *sequence_biases):
        seq_kv = k.size(2)

        # Reads Sk, which the kernel passes to the mod at runtime.
        def tail_mod(score, b, h, q_idx, kv_idx):
            return torch.where(kv_idx + 300 >= seq_kv, score - 2.0, score)

        def relative_mod(score, b, h, q_idx, kv_idx):
            return score + relative[h, q_idx - kv_idx + 4095]

        # The negative index wraps by the runtime Sk.
        def sequence_mod(score, b, h, q_idx, kv_idx):
            kv_bias, pair_bias = sequence_biases
            return score + kv_bias[kv_idx - seq_kv] + pair_bias[q_idx, kv_idx]

        mods = {
            True: score_mod,
            "tail": tail_mod,
            "relative": relative_mod,
            "sequence": sequence_mod,
        }
        return flex_attention(
            q,
            k,
            v,
            block_mask=block_mask,
            score_mod=mods.get(use_score_mod),
            scale=qk_dim**-0.5,
            enable_gqa=True,
            kernel_options=kernel_options,
        )

    torch._dynamo.reset()
    compiled = torch.compile(
        attention,
        fullgraph=True,
        dynamic=dynamic,
        backend="eager" if backend is None else "inductor",
    )
    results = []
    generated_codes = []
    from torch._inductor.graph import GraphLowering

    for batch, seq_q, seq_kv in shapes:
        query, key, value = _make_qkv(
            device=device,
            batch=batch,
            q_heads=q_heads,
            kv_heads=kv_heads,
            seq_q=seq_q,
            seq_kv=seq_kv,
            qk_dim=qk_dim,
            v_dim=v_dim,
            dtype=dtype,
            seed=seq_q + seq_kv,
        )
        if mask == "kv_batch_1":
            key, value = key[:1].clone(), value[:1].clone()
        if mask == "sequence":
            generator = torch.Generator(device=device).manual_seed(seq_q)
            kv_keep, q_keep = (
                (torch.rand(shape, device=device, generator=generator) > 0.4).int()
                for shape in ((seq_kv,), (seq_q,))
            )
            mask_mods["sequence"] = lambda b, h, q, kv: (
                kv_keep[kv] * q_keep[q] + q - kv >= 0
            )
        if dualwave:
            # BHSD views of [B, S, H, D] memory.
            query, key, value = (
                t.transpose(1, 2).contiguous().transpose(1, 2)
                for t in (query, key, value)
            )
        block_mask = None
        if mask is not None:
            block_mask = create_block_mask(
                mask_mods[mask],
                batch if mask == "kv_batch_1" else 1,
                1,
                seq_q,
                seq_kv,
                device=device,
                BLOCK_SIZE=block_size,
            )
        input_dtype = torch.float64 if backend is None else query.dtype
        inputs = [
            t.detach().to(input_dtype, copy=True).requires_grad_()
            for t in (query, key, value)
        ]
        sequence_biases = ()
        if use_score_mod == "sequence":
            generator = torch.Generator(device=device).manual_seed(seq_kv)
            sequence_biases = tuple(
                torch.randn(shape, device=device, generator=generator).to(
                    torch.float64 if backend is None else torch.float32
                )
                for shape in ((seq_kv,), (seq_q, seq_kv))
            )
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            stack.enter_context(
                mock.patch.object(
                    GraphLowering, "save_output_code", generated_codes.append
                )
            )
            output = compiled(*inputs, block_mask, *sequence_biases)
        torch.manual_seed(seq_q)
        output.backward(torch.randn_like(output, dtype=query.dtype).to(input_dtype))
        results.append((output.detach(), *(t.grad for t in inputs)))
    return results, generated_codes


def _dualwave_mod_case(
    batch,
    q_heads,
    kv_heads,
    seq_q,
    seq_kv,
    mask=None,
    score_mod=None,
    block=128,
    dtype=torch.bfloat16,
    dims=(128, 128),
):
    return batch, q_heads, kv_heads, seq_q, seq_kv, mask, score_mod, block, dtype, dims


# Dual-wave forwards with mods; "kv_batch_1" cases read one K/V batch.
_DUALWAVE_MOD_CASES = {
    "alibi": _dualwave_mod_case(1, 8, 2, 1000, 1050, score_mod="alibi"),
    "random_lists_per_kv_head": _dualwave_mod_case(2, 8, 2, 640, 1024, "random"),
    "captured_bias_qk64_v128": _dualwave_mod_case(
        2, 4, 4, 512, 640, score_mod="bias", dtype=torch.float16, dims=(64, 128)
    ),
    "causal_64_d256": _dualwave_mod_case(
        1, 4, 2, 1024, 1024, "causal", block=64, dims=(256, 256)
    ),
    "kv_batch_1_qk192_v128": _dualwave_mod_case(
        3, 4, 2, 512, 768, "document", dims=(192, 128)
    ),
}


def _dualwave_wide(dims):
    """Whether (QK, V) ``dims`` need FLYDSL_DUALWAVE_WIDE."""
    return max(dims) > 128


def _dualwave_mod_inputs(case, device):
    """BHSD views of [B, S, H, D] Q/K/V, the BlockMask (or None), the BlockMask
    for Triton, and the score_mod of a ``_DUALWAVE_MOD_CASES`` case."""
    batch, q_heads, kv_heads, seq_q, seq_kv, mask, score_mod, block, dtype, dims = (
        _DUALWAVE_MOD_CASES[case]
    )
    qk_dim, v_dim = dims
    query, key, value = _make_qkv(
        device=device,
        batch=batch,
        q_heads=q_heads,
        kv_heads=kv_heads,
        seq_q=seq_q,
        seq_kv=seq_kv,
        qk_dim=qk_dim,
        v_dim=v_dim,
        seed=seq_q + seq_kv,
        transposed=True,
        dtype=dtype,
    )
    if case.startswith("kv_batch_1"):
        key, value = key[:1], value[:1]
    torch.manual_seed(11)
    if score_mod == "alibi":
        score_mod = _alibi_mod
    elif score_mod == "bias":
        bias = torch.randn(batch, q_heads, seq_q, seq_kv, device=device)
        score_mod = lambda score, b, h, q, kv: score + bias[b, h, q, kv]  # noqa: E731
    documents = (torch.arange(max(seq_q, seq_kv), device=device) * 7 // 900).to(
        torch.int64
    )
    mask_mods = {
        "causal": lambda b, h, q, kv: q >= kv,
        "document": lambda b, h, q, kv: (documents[q] == documents[kv]) & (q >= kv),
        # Disagrees with the random lists and depends on the head.
        "random": lambda b, h, q, kv: (q + 2 * kv + h) % 3 != 0,
    }
    if mask is None:
        return query, key, value, None, None, score_mod
    if mask != "random":
        block_mask = create_block_mask(
            mask_mods[mask],
            batch if case.startswith("kv_batch_1") else 1,
            1,
            seq_q,
            seq_kv,
            device=device,
            BLOCK_SIZE=block,
        )
        return query, key, value, block_mask, block_mask, score_mod
    # A per-KV-head BlockMask serves every query head of its group.
    generator = torch.Generator().manual_seed(seq_q)
    lists = _random_block_lists(
        generator, batch, kv_heads, -(-seq_q // block), -(-seq_kv // block), garbage=0
    )

    def from_lists(lists):
        return BlockMask.from_kv_blocks(
            *(t.to(device) for t in lists),
            BLOCK_SIZE=block,
            mask_mod=mask_mods["random"],
            seq_lengths=(seq_q, seq_kv),
        )

    group = q_heads // kv_heads
    reference = from_lists(
        _sorted_block_lists([t.repeat_interleave(group, dim=1) for t in lists])
    )
    return query, key, value, from_lists(lists), reference, score_mod


def _symbolic_graph(*hints):
    """A graph handler whose sizevars reason about backed size symbols with
    ``hints``; returns it and the symbols."""
    from torch._dynamo.source import ConstantSource
    from torch._inductor.sizevars import SizeVarAllocator
    from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv

    shape_env = ShapeEnv()
    symbols = [
        shape_env.create_symbol(
            hint, ConstantSource(f"size_{index}"), dynamic_dim=DimDynamic.DYNAMIC
        )
        for index, hint in enumerate(hints)
    ]
    return _FakeGraph(sizevars=SizeVarAllocator(shape_env)), symbols


def _symbolic_node(size, dtype=torch.bfloat16):
    """A contiguous fake node of sympy ``size``."""
    stride = [sympy.Integer(1)] * len(size)
    for index in range(len(size) - 2, -1, -1):
        stride[index] = stride[index + 1] * size[index + 1]
    return _FakeNode(size, stride, dtype, numel=sympy.Mul(*size))


def _symbolic_forward_inputs(
    batch, seq_q, seq_kv, *, q_heads=8, kv_heads=2, kv_batch=None
):
    from torch.utils._sympy.functions import CeilDiv

    inputs = _supported_fake_forward_inputs()
    kv_batch = batch if kv_batch is None else kv_batch
    q_blocks = (
        1 if not isinstance(seq_q, sympy.Expr) and seq_q < 128 else CeilDiv(seq_q, 128)
    )
    counts = [1, 1, q_blocks]
    indices = [*counts, CeilDiv(seq_kv, 128)]
    inputs.update(
        query=_symbolic_node([batch, q_heads, seq_q, 128]),
        key=_symbolic_node([kv_batch, kv_heads, seq_kv, 128]),
        value=_symbolic_node([kv_batch, kv_heads, seq_kv, 128]),
        logsumexp=_symbolic_node([batch, q_heads, seq_q], torch.float32),
        max_scores=_symbolic_node([batch, q_heads, seq_q], torch.float32),
        kv_num_blocks=_symbolic_node(counts, torch.int32),
        kv_indices=_symbolic_node(indices, torch.int32),
        full_kv_num_blocks=_symbolic_node(counts, torch.int32),
        full_kv_indices=_symbolic_node(indices, torch.int32),
        mask_graph=SimpleNamespace(
            graph_module=torch.fx.symbolic_trace(lambda b, h, q, kv: q >= kv)
        ),
    )
    return inputs


def _bshd_stride(batch, heads, sequence, dimension):
    del batch
    return [sequence * heads * dimension, dimension, heads * dimension, 1]


def _dualwave_fake_inputs(
    *,
    batch=1,
    q_heads=8,
    kv_heads=None,
    seq_q=1024,
    seq_kv=None,
    qk_dim=128,
    v_dim=None,
    dtype=torch.bfloat16,
    bshd=True,
    mask_fn=lambda b, h, q, kv: q >= kv,
    block_mask_is_dense=False,
    partial_width=None,
    full_width=None,
    mask_batch=1,
    mask_heads=1,
):
    """Fake dual-wave gate inputs; the default metadata is a causal 128x128
    ``create_block_mask``."""
    kv_heads = q_heads if kv_heads is None else kv_heads
    seq_kv = seq_q if seq_kv is None else seq_kv
    v_dim = qk_dim if v_dim is None else v_dim

    def node(heads, sequence, dimension):
        size = (batch, heads, sequence, dimension)
        stride = _bshd_stride(*size) if bshd else _contiguous_stride(size)
        return _FakeNode(size, stride, dtype)

    def meta(size):
        return _FakeNode(size, _contiguous_stride(size), torch.int32)

    q_blocks = -(-seq_q // 128)
    kv_blocks = -(-seq_kv // 128)
    if block_mask_is_dense:
        mask_fn = lambda b, h, q, kv: torch.full((), True)  # noqa: E731
        partial_width = 1 if partial_width is None else partial_width
    partial_width = kv_blocks if partial_width is None else partial_width
    full_width = kv_blocks if full_width is None else full_width
    counts = [mask_batch, mask_heads, q_blocks]
    return {
        "query": node(q_heads, seq_q, qk_dim),
        "key": node(kv_heads, seq_kv, qk_dim),
        "value": node(kv_heads, seq_kv, v_dim),
        "logsumexp": meta([batch, q_heads, seq_q]),
        "max_scores": meta([batch, q_heads, seq_q]),
        "kv_num_blocks": meta(counts),
        "kv_indices": meta([*counts, partial_width]),
        "full_kv_num_blocks": meta(counts),
        "full_kv_indices": meta([*counts, full_width]),
        "subgraph": SimpleNamespace(
            graph_module=torch.fx.symbolic_trace(lambda score, b, h, q, kv: score)
        ),
        "mask_graph": SimpleNamespace(graph_module=_mask_graph(mask_fn)),
        "score_mod_other_buffers": [],
        "mask_mod_other_buffers": [],
        "scale": qk_dim**-0.5,
        "sparse_q_block_size": 128,
        "sparse_kv_block_size": 128,
        "block_mask_is_dense": block_mask_is_dense,
    }


def _dualwave_choice_result(inputs, *, graph=None, **kwargs):
    """``(config, reason)`` of offering the dual-wave forward."""
    config, _, reason = _forward_choice(inputs, graph, variant="dualwave", **kwargs)
    return config, reason


def _make_qkv(
    *,
    device="cuda",
    batch=1,
    q_heads=2,
    kv_heads=None,
    seq_q=256,
    seq_kv=None,
    qk_dim=128,
    v_dim=128,
    seed=0,
    transposed=False,
    dtype=torch.bfloat16,
):
    kv_heads = q_heads if kv_heads is None else kv_heads
    seq_kv = seq_q if seq_kv is None else seq_kv
    torch.manual_seed(seed)

    def make(heads, sequence, dimension):
        if not transposed:
            return torch.randn(
                batch,
                heads,
                sequence,
                dimension,
                device=device,
                dtype=dtype,
            )
        return torch.randn(
            batch,
            sequence,
            heads,
            dimension,
            device=device,
            dtype=dtype,
        ).transpose(1, 2)

    return (
        make(q_heads, seq_q, qk_dim),
        make(kv_heads, seq_kv, qk_dim),
        make(kv_heads, seq_kv, v_dim),
    )


def _listed_blocks(counts, indices, kv_blocks):
    """The [..., Q blocks, KV blocks] map of the blocks of one BlockMask list."""
    listed = torch.arange(indices.size(-1), device=indices.device) < counts[..., None]
    listed &= (indices >= 0) & (indices < kv_blocks)
    dense = torch.zeros(
        *indices.shape[:-1], kv_blocks + 1, dtype=torch.bool, device=indices.device
    )
    dense.scatter_(-1, torch.where(listed, indices, kv_blocks).long(), True)
    return dense[..., :kv_blocks]


def _with_listed_blocks(block_mask):
    """``block_mask`` with its block lists folded into its mask_mod, which eager
    flex_attention evaluates alone: keys of full blocks are kept, of partial
    blocks per the mask_mod, of other blocks dropped."""
    if block_mask is None:
        return None
    q_block, kv_block = block_mask.BLOCK_SIZE
    kv_blocks = -(-block_mask.seq_lengths[1] // kv_block)
    partial = _listed_blocks(block_mask.kv_num_blocks, block_mask.kv_indices, kv_blocks)
    full = torch.zeros_like(partial)
    if block_mask.full_kv_num_blocks is not None:
        full = _listed_blocks(
            block_mask.full_kv_num_blocks, block_mask.full_kv_indices, kv_blocks
        )
    mask_mod = block_mask.mask_mod
    batch, heads = partial.shape[:2]

    def listed_mask_mod(b, h, q_idx, kv_idx):
        block = (b % batch, h % heads, q_idx // q_block, kv_idx // kv_block)
        return full[block] | (partial[block] & mask_mod(b, h, q_idx, kv_idx))

    listed = copy.copy(block_mask)
    listed.mask_mod = listed_mask_mod
    return listed


@contextlib.contextmanager
def _as_gfx950():
    """Lower as for a full gfx950, whatever the current device reports."""
    from flykernels.flex_attention.target import GFX950_LIMITS

    with (
        mock.patch.object(
            flex_flydsl_attention, "_is_gfx950_device", return_value=True
        ),
        mock.patch.object(flex_flydsl_backward, "_is_gfx950_device", return_value=True),
        mock.patch.object(flex_flydsl_attention, "_is_flex_device", return_value=True),
        mock.patch.object(flex_flydsl_backward, "_is_flex_device", return_value=True),
        mock.patch.object(
            flex_flydsl_attention, "_target_limits", return_value=GFX950_LIMITS
        ),
        mock.patch.object(
            flex_flydsl_backward, "_target_limits", return_value=GFX950_LIMITS
        ),
    ):
        yield


def _fused_backward():
    """Route every FlyDSL backward to the fused template."""
    return mock.patch.object(
        flex_flydsl_backward,
        "_get_flydsl_split_backward_config",
        return_value=(None, "fused backward under test"),
    )


def _bottom_right_mask(seq_q, seq_kv, device, *, batch=1):
    return create_block_mask(
        lambda b, h, q, kv: q + seq_kv - seq_q >= kv,
        batch,
        1,
        seq_q,
        seq_kv,
        device=device,
    )


def _cases(**cases):
    return [subtest(case, name=name) for name, case in cases.items()]


def _case_values(case, arity):
    """(argument values, name, decorators) of a ``parametrize`` case taking
    ``arity`` arguments."""
    if isinstance(case, subtest):
        values, name, decorators = case.arg_values, case.name, case.decorators
    else:
        values, name, decorators = case, None, []
    values = tuple(values) if arity > 1 else (values,)
    if name is None:
        name = "_".join(str(value) for value in values)
    return values, name, list(decorators or [])


# Wide head-dim sweep cases beyond a representative few run with the slow tests,
# which CI also runs on gfx950.
_SLOW = [slowTest]


def _paired(*axes):
    """``parametrize`` arguments covering every value of each ``(names, cases)``
    axis once, cycling the shorter axes, instead of their full product."""
    names = [[name.strip() for name in axis_names.split(",")] for axis_names, _ in axes]
    length = max(len(cases) for _, cases in axes)
    paired = []
    for index in range(length):
        values, labels, decorators = [], [], []
        for axis_names, (_, cases) in zip(names, axes):
            case_values, label, case_decorators = _case_values(
                cases[index % len(cases)], len(axis_names)
            )
            values.extend(case_values)
            labels.append(label)
            decorators.extend(case_decorators)
        paired.append(
            subtest(tuple(values), name="_".join(labels), decorators=decorators)
        )
    return ",".join(itertools.chain.from_iterable(names)), paired


def _subtests(arg_names, cases):
    """Like ``parametrize``, but runs each case as a subtest of one test, for
    host-only checks that need no separate compile or device state."""
    names = [name.strip() for name in arg_names.split(",")]

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            for case in cases:
                values, label, decorators = _case_values(case, len(names))
                if decorators:
                    raise ValueError(f"{label}: decorated cases need parametrize")
                torch._dynamo.reset()
                counters.clear()
                with self.subTest(label):
                    fn(self, *args, **dict(zip(names, values)), **kwargs)

        del wrapper.__wrapped__
        signature = inspect.signature(fn)
        wrapper.__signature__ = signature.replace(
            parameters=[
                param
                for name, param in signature.parameters.items()
                if name not in names
            ]
        )
        return wrapper

    return decorator


class TestFlyDSLFlexAttentionBackend(TestCase):
    def setUp(self):
        super().setUp()
        # Probed per test rather than at import, so collection does not touch the GPU.
        if not _has_gfx950_flydsl():
            self.skipTest("requires gfx950 and a built FlyDSL runtime")

    @parametrize("qk_dim", [128, 192])
    @parametrize("partial", [False, True])
    def test_split_kv_reduction(self, device, qk_dim, partial):
        query, key, value = _make_qkv(
            device=device,
            q_heads=4,
            seq_q=1,
            seq_kv=2048,
            qk_dim=qk_dim,
            seed=17,
        )
        counts = torch.arange(4, device=device, dtype=torch.int32).view(1, 4, 1)
        zero_counts = torch.zeros_like(counts)
        block_ids = torch.tensor([0, 5, 15], device=device, dtype=torch.int32)
        indices = block_ids.view(1, 1, 1, 3).expand(1, 4, 1, 3).contiguous()

        def mask_mod(b, h, q_idx, kv_idx):
            return kv_idx % 2 == 0 if partial else kv_idx >= 0

        block_mask = BlockMask.from_kv_blocks(
            counts if partial else zero_counts,
            indices,
            zero_counts if partial else counts,
            indices,
            BLOCK_SIZE=128,
            mask_mod=mask_mod,
            seq_lengths=(1, 2048),
            compute_q_blocks=False,
        )

        def attention(q, k, v):
            return flex_attention(
                q,
                k,
                v,
                block_mask=block_mask,
                kernel_options={"BACKEND": "FLYDSL", "FLYDSL_SPLIT_KV": True},
                return_aux=AuxRequest(lse=True, max_scores=True),
            )

        with _forward_configs() as configs:
            output, aux = torch.compile(attention, fullgraph=True)(query, key, value)
        self.assertGreater(configs[-1].kv_splits, 1)
        positions = torch.arange(2048, device=device)
        active_blocks = (
            torch.arange(3, device=device)[None, :, None]
            < torch.arange(4, device=device)[:, None, None]
        )
        keep = (
            (
                active_blocks
                & ((positions // 128)[None, None, :] == block_ids[None, :, None])
            )
            .any(dim=1)
            .view(1, 4, 1, 2048)
        )
        if partial:
            keep = keep & (positions % 2 == 0)
        reference = torch.nn.functional.scaled_dot_product_attention(
            query.float(), key.float(), value.float(), attn_mask=keep
        ).to(query.dtype)
        scores = (query.float() @ key.float().transpose(-1, -2)) * qk_dim**-0.5
        scores = scores.masked_fill(~keep, float("-inf"))
        self.assertEqual(output, reference, atol=0.025, rtol=0.025)
        self.assertEqual(aux.lse, scores.logsumexp(-1), atol=0.025, rtol=0.025)
        self.assertEqual(aux.max_scores, scores.amax(-1), atol=0.025, rtol=0.025)
        self.assertEqual(output[:, 0], torch.zeros_like(output[:, 0]), atol=0, rtol=0)
        self.assertTrue(torch.isneginf(aux.lse[:, 0]).all())
        self.assertTrue(torch.isneginf(aux.max_scores[:, 0]).all())

    @parametrize("seq_q", [1, 256])
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_dense_default_uses_isolated_backend(self, device, seq_q):
        query, key, value = _make_qkv(device=device, seq_q=seq_q, seq_kv=256)
        compiled = torch.compile(
            lambda q, k, v: flex_attention(
                q, k, v, kernel_options={"BACKEND": "FLYDSL"}
            ),
            fullgraph=True,
        )
        with (
            mock.patch(
                "torch._inductor.kernel.flex.flex_attention._use_flex_decoding",
                side_effect=AssertionError("FlyDSL reached Triton decode selection"),
            ),
            mock.patch(
                "torch._inductor.kernel.flex.flex_attention."
                "flex_attention_template.maybe_append_choice",
                side_effect=AssertionError("FlyDSL registered a Triton candidate"),
            ),
        ):
            output, code = run_and_get_code(compiled, query, key, value)
        self.assertIn(_FUSED_FORWARD, "\n".join(code))
        reference = torch.nn.functional.scaled_dot_product_attention(
            query.float(), key.float(), value.float()
        ).to(query.dtype)
        self.assertEqual(output, reference, atol=0.025, rtol=0.025)

    @parametrize("available", [True, False])
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_backend_tuple_falls_back_without_flykernels(self, device, available):
        query, key, value = (t.requires_grad_() for t in _make_qkv(device=device))
        reason = None if available else "requires the optional dependency"

        def attention(q, k, v):
            return flex_attention(
                q, k, v, kernel_options={"BACKEND": ("FLYDSL", "TRITON")}
            )

        torch._dynamo.reset()
        with (
            mock.patch.object(
                flydsl_kernels, "unavailable_reason", return_value=reason
            ),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            output, code = run_and_get_code(
                torch.compile(attention, fullgraph=True), query, key, value
            )
            output.sum().backward()
        dropped = [w for w in caught if "dropping FLYDSL" in str(w.message)]
        self.assertEqual(bool(dropped), not available)
        self.assertEqual(_FUSED_FORWARD in "\n".join(code), available)
        reference = torch.nn.functional.scaled_dot_product_attention(
            query.float(), key.float(), value.float()
        ).to(query.dtype)
        self.assertEqual(output, reference, atol=0.025, rtol=0.025)
        self.assertIsNotNone(query.grad)

    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_computed_mask_capture(self, device):
        query, key, value = _make_qkv(device=device)
        ends = torch.arange(256, device=device, dtype=torch.int32)
        counts = torch.full((1, 1, 2), 2, device=device, dtype=torch.int32)
        indices = torch.tensor([[[[0, 1], [0, 1]]]], device=device, dtype=torch.int32)
        full_counts = torch.zeros_like(counts)
        full_indices = torch.zeros_like(indices)

        def attention(q, k, v, document_ends):
            computed_ends = document_ends + 1

            def mask_mod(b, h, q_idx, kv_idx):
                return kv_idx < computed_ends[q_idx]

            block_mask = BlockMask.from_kv_blocks(
                counts,
                indices,
                full_counts,
                full_indices,
                BLOCK_SIZE=128,
                mask_mod=mask_mod,
                seq_lengths=(256, 256),
                compute_q_blocks=False,
            )
            return flex_attention(
                q, k, v, block_mask=block_mask, kernel_options={"BACKEND": "FLYDSL"}
            )

        output, code = run_and_get_code(
            torch.compile(attention, fullgraph=True), query, key, value, ends
        )
        self.assertIn(_FUSED_FORWARD, "\n".join(code))
        reference = torch.nn.functional.scaled_dot_product_attention(
            query.float(), key.float(), value.float(), is_causal=True
        ).to(query.dtype)
        # Match the bf16 scaled-Q precision used by the forward kernel.
        self.assertEqual(output, reference, atol=0.025, rtol=0.025)


instantiate_device_type_tests(
    TestFlyDSLFlexAttentionBackend, globals(), only_for=("cuda",)
)


class TestFlyDSLFlexAttentionConfig(TestCase):
    @parametrize(
        "arch,warp_size,flex,gfx950",
        [
            subtest(("gfx950", 64, True, True), name="gfx950"),
            subtest(("gfx942", 64, True, False), name="gfx942"),
            subtest(("gfx1201", 32, True, False), name="gfx1201"),
            subtest(("gfx1201", 64, False, False), name="gfx1201_wave64"),
            subtest(("gfx90a", 64, False, False), name="gfx90a"),
        ],
    )
    def test_flex_device_arches(self, arch, warp_size, flex, gfx950):
        """The forward and fused backward take every arch flykernels targets
        at its wave size; the split backward takes gfx950 only."""
        from torch._inductor.codegen.flydsl import flydsl_scheduling

        device = torch.device("cuda", 0)
        with (
            mock.patch.object(
                flex_flydsl_attention.flydsl_kernels,
                "unavailable_reason",
                return_value="",
            ),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(warp_size=warp_size),
            ),
            mock.patch.object(
                flydsl_scheduling, "_get_flydsl_device_arch", return_value=arch
            ),
        ):
            self.assertEqual(flex_flydsl_attention._is_flex_device(device), flex)
            self.assertEqual(flex_flydsl_attention._is_gfx950_device(device), gfx950)

    @parametrize(
        "option,value,error",
        [
            *(
                subtest(
                    ("FLYDSL_SPLIT_KV", value, "FLYDSL_SPLIT_KV must be a bool or"),
                    name=f"split_kv_{name}",
                )
                for value, name in (
                    (0, "0"),
                    (-2, "neg"),
                    (257, "over_cap"),
                    ("yes", "str"),
                    (1.5, "float"),
                )
            ),
            subtest(
                ("FLYDSL_HEAD_SLOW_ORDER", 1, "FLYDSL_HEAD_SLOW_ORDER must be a bool"),
                name="head_slow_order",
            ),
            subtest(
                ("FLYDSL_DUALWAVE_CAUSAL", 1, "FLYDSL_DUALWAVE_CAUSAL must be a bool"),
                name="dualwave_causal",
            ),
            subtest(
                ("fwd_FLYDSL_DUALWAVE_WIDE", "yes", "DUALWAVE_WIDE must be a bool"),
                name="dualwave_wide",
            ),
            subtest(
                ("bwd_FLYDSL_DUALWAVE_WIDE", True, "applies only to the fwd pass"),
                name="dualwave_wide_wrong_pass",
            ),
            subtest(
                (
                    "fwd_FLYDSL_WIDE_SINGLE_PASS",
                    "yes",
                    "WIDE_SINGLE_PASS must be a bool",
                ),
                name="wide_single_pass",
            ),
            subtest(
                ("FLYDSL_SPLITKV", True, "Unknown FlyDSL kernel option"), name="typo"
            ),
            subtest(
                ("bwd_FLYDSL_SPLIT_KV", True, "applies only to the fwd pass"),
                name="wrong_pass",
            ),
            subtest(
                ("FLYDSL_DQ_ACCUM_FP32", 1, "FLYDSL_DQ_ACCUM_FP32 must be a bool"),
                name="dq_accum_fp32",
            ),
            subtest(
                ("bwd_FLYDSL_DQ_ACCUM_FP32", "yes", "DQ_ACCUM_FP32 must be a bool"),
                name="bwd_dq_accum_fp32",
            ),
            subtest(
                ("fwd_FLYDSL_DQ_ACCUM_FP32", True, "applies only to the bwd pass"),
                name="dq_accum_fp32_wrong_pass",
            ),
            subtest(
                ("FLYDSL_SPLIT_BACKWARD", 1, "SPLIT_BACKWARD must be a bool or None"),
                name="split_backward",
            ),
            subtest(
                ("fwd_FLYDSL_SPLIT_BACKWARD", True, "applies only to the bwd pass"),
                name="split_backward_wrong_pass",
            ),
            *(
                subtest(
                    ("bwd_FLYDSL_DQ_SLOTS", value, "DQ_SLOTS must be a positive int"),
                    name=f"dq_slots_{name}",
                )
                for value, name in ((0, "0"), (True, "bool"), (2.0, "float"))
            ),
            subtest(
                ("fwd_FLYDSL_DQ_SLOTS", 2, "applies only to the bwd pass"),
                name="dq_slots_wrong_pass",
            ),
        ],
    )
    def test_invalid_kernel_options(self, option, value, error):
        query, key, value_tensor = _make_qkv(device="cpu", seq_q=1, seq_kv=256)
        with self.assertRaisesRegex(ValueError, error):
            flex_attention(
                query,
                key,
                value_tensor,
                kernel_options={"BACKEND": "FLYDSL", option: value},
            )

    def test_dq_slots_none_is_unset(self):
        from torch._inductor.kernel.flex.flex_attention import _flydsl_option

        options = {
            "BACKEND": "FLYDSL",
            "FLYDSL_DQ_SLOTS": 4,
            "bwd_FLYDSL_DQ_SLOTS": None,
        }
        torch.nn.attention.flex_attention._check_flydsl_options(options)
        self.assertEqual(_flydsl_option(options, "bwd", "FLYDSL_DQ_SLOTS"), 4)
        del options["FLYDSL_DQ_SLOTS"]
        self.assertIsNone(_flydsl_option(options, "bwd", "FLYDSL_DQ_SLOTS"))

    def test_printer_parenthesizes_floor_division(self):
        from torch._inductor.codegen.flydsl.flydsl_flex_kernel import flydsl_pexpr
        from torch.utils._sympy.functions import FloorDiv

        s0, s1 = sympy.symbols("s0 s1", integer=True, positive=True)
        for expr in (
            FloorDiv(s0 + 3, 4),
            FloorDiv(s0, s1 + 1),
            2 * FloorDiv(s0 - 1, s1) + 1,
        ):
            printed = flydsl_pexpr(expr)
            for values in ((256, 3), (385, 7)):
                with self.subTest(expr=printed, values=values):
                    self.assertEqual(
                        eval(printed, {"s0": values[0], "s1": values[1]}),
                        int(expr.subs({s0: values[0], s1: values[1]})),
                    )

    def test_printer_python_semantics(self):
        """%, max, min and bitwise ops print as runtime shim calls, which keep
        Python's semantics on FlyDSL values; other functions raise."""
        from torch._inductor.codegen.flydsl.flydsl_flex_kernel import (
            flydsl_pexpr,
            UnprintableExpr,
        )
        from torch._inductor.codegen.flydsl.flydsl_ops import RUNTIME_ALIAS
        from torch.utils._sympy.functions import (
            BitwiseFn_bitwise_and,
            BitwiseFn_bitwise_or,
            BitwiseFn_bitwise_xor,
            IntTrueDiv,
            Max,
            Min,
            ModularIndexing,
            PythonMod,
            TruncToInt,
        )

        u0, u1 = sympy.symbols("u0 u1", integer=True)
        runtime = SimpleNamespace(
            abs=abs,
            remainder=operator.mod,
            maximum=max,
            minimum=min,
            bitwise_and=operator.and_,
            bitwise_or=operator.or_,
            bitwise_xor=operator.xor,
        )
        for expr in (
            PythonMod(u0, 7),
            PythonMod(u0 + u1, -7),
            ModularIndexing(u0 + 64, 4, 5),
            Max(u0, 5, -u1),
            Min(u0, 5),
            BitwiseFn_bitwise_xor(BitwiseFn_bitwise_and(u0, 12), 5),
            BitwiseFn_bitwise_or(u0, u1),
            abs(u0) + u1**2,
            abs(PythonMod(u0, 7) - 10),
        ):
            printed = flydsl_pexpr(expr)
            # Python's operators would act on FlyDSL values.
            self.assertNotRegex(printed, r"(?<!\.)\b(abs|max|min)\(| % | & | \| | \^ ")
            for values in ((-40, 3), (17, -5)):
                with self.subTest(expr=printed, values=values):
                    self.assertEqual(
                        eval(
                            printed,
                            {RUNTIME_ALIAS: runtime, "u0": values[0], "u1": values[1]},
                        ),
                        int(expr.subs({u0: values[0], u1: values[1]})),
                    )
        with self.assertRaisesRegex(
            UnprintableExpr, "cannot compute TruncToInt"
        ) as caught:
            flydsl_pexpr(TruncToInt(IntTrueDiv(u0, 3)))
        # Subprocess compiles pickle lowering errors.
        self.assertEqual(
            str(pickle.loads(pickle.dumps(caught.exception))), str(caught.exception)
        )

    def test_invalid_kernel_option_under_compile(self):
        query, key, value = _make_qkv(device="cpu", seq_q=1, seq_kv=256)
        for fullgraph, error in (
            (False, ValueError),
            (True, torch._dynamo.exc.Unsupported),
        ):
            torch._dynamo.reset()
            compiled = torch.compile(
                lambda q, k, v: flex_attention(
                    q,
                    k,
                    v,
                    kernel_options={"BACKEND": "FLYDSL", "bwd_FLYDSL_DQ_SLOTS": 0},
                ),
                fullgraph=fullgraph,
                backend="eager",
            )
            with (
                self.subTest(fullgraph=fullgraph),
                self.assertRaisesRegex(error, "DQ_SLOTS must be a positive int"),
            ):
                compiled(query, key, value)

    def test_split_kv_limit_matches_plan(self):
        from flykernels.flex_attention.plan import _MAX_KV_SPLITS

        from torch.nn.attention.flex_attention import _FLYDSL_MAX_KV_SPLITS

        self.assertEqual(_FLYDSL_MAX_KV_SPLITS, _MAX_KV_SPLITS)

    def test_flydsl_options_dropped_for_other_backends(self):
        from torch.nn.attention.flex_attention import _check_flydsl_options

        for backend in ({"BACKEND": "TRITON"}, {}):
            options = {
                **backend,
                "fwd_FLYDSL_SPLIT_KV": 4,
                "FLYDSL_DQ_ACCUM_FP32": 1,
                "bwd_FLYDSL_SPLIT_KV": True,
                "FLYDSL_FOO": True,
                "BLOCK_M": 64,
            }
            _check_flydsl_options(options)
            self.assertEqual(options, {**backend, "BLOCK_M": 64})
        options = {"BACKEND": "FLYDSL", "fwd_FLYDSL_SPLIT_KV": 4}
        _check_flydsl_options(options)
        self.assertEqual(options, {"BACKEND": "FLYDSL", "fwd_FLYDSL_SPLIT_KV": 4})

    @parametrize(
        "shape,stride,supported,metadata",
        [
            subtest(
                ((2, 3, 4, 5), (60, 20, 5, 1), (True,) * 2, True), name="contiguous"
            ),
            subtest(
                ((2, 1, 4, 5), (20, 99, 5, 1), (True,) * 2, True),
                name="size_one_dimension",
            ),
            subtest(
                ((2, 3, 4, 5), (120, 40, 5, 1), (True,) * 2, False),
                name="strided",
            ),
            subtest(
                ((2, 3, 4, 5), (60, 20, 1, 4), (False,) * 2, False),
                name="head_dim_stride",
            ),
            subtest(
                ((2, 3, 4, 5), (0, 20, 5, 1), (False, True), False),
                name="zero_batch_stride",
            ),
            subtest(
                ((2, 3, 4, 5), (20, 0, 5, 1), (False,) * 2, False),
                name="zero_head_stride",
            ),
            subtest(
                ((2, 0, 4, 5), (0, 20, 5, 1), (True,) * 2, False),
                name="zero_size_strict",
            ),
            subtest(
                ((2, 0, 4, 5), (20, 20, 5, 1), (True,) * 2, True),
                name="zero_size_metadata",
            ),
            subtest(
                ((2, 3, 4, 5), (20, 5, 1), (False,) * 2, False),
                name="rank_mismatch",
            ),
            subtest(((), (), (False,) * 2, True), name="scalar_metadata"),
        ],
    )
    def test_bhsd_stride_checks(self, shape, stride, supported, metadata):
        with V.set_graph_handler(_fake_graph()):
            for broadcast_batch, expected in zip((False, True), supported):
                self.assertEqual(
                    _get_supported_bhsd_stride(
                        _FakeNode(shape, stride), broadcast_batch=broadcast_batch
                    ),
                    tuple(stride) if expected else None,
                )
            self.assertEqual(
                flydsl_kernels.interface._is_contiguous(
                    flydsl_kernels.interface.TensorSpec(shape, stride, torch.int32)
                ),
                metadata,
            )

    @parametrize(
        "hints,kv_batch",
        [
            subtest(((3, 1000, 1500), None), name="ragged_prefill"),
            subtest(((3, 1024, 2048), None), name="aligned_prefill"),
            subtest(((3, 4, 1500), None), name="decode"),
            subtest(((3, 1000, 1500), 1), name="kv_batch_1"),
        ],
    )
    def test_symbolic_sizes_reach_the_forward_at_runtime(self, hints, kv_batch):
        graph, (batch, seq_q, seq_kv) = _symbolic_graph(*hints)
        decode = hints[1] < 128
        q_blocks = 1 if decode else None
        inputs = _symbolic_forward_inputs(batch, seq_q, seq_kv, kv_batch=kv_batch)
        if decode:
            for name in ("kv_num_blocks", "full_kv_num_blocks"):
                inputs[name] = _symbolic_node([1, 1, 1], torch.int32)
            for name in ("kv_indices", "full_kv_indices"):
                width = inputs[name].get_size()[-1]
                inputs[name] = _symbolic_node([1, 1, 1, width], torch.int32)
        forward, _ = _fake_choice_result(inputs, graph)
        self.assertTrue(forward.runtime_sizes)
        config = forward.kwargs
        self.assertEqual(
            [
                config[name]
                for name in (
                    "batch_size",
                    "seq_q",
                    "seq_kv",
                    "num_q_blocks",
                    "max_partial_blocks",
                    "max_full_blocks",
                )
            ],
            [None, None, None, q_blocks, None, None],
        )
        self.assertEqual(
            (config["num_q_heads"], config["num_kv_heads"], config["qk_head_dim"]),
            (8, 2, 128),
        )
        # Strides that span a sequence are multiples of the runtime length.
        query_stride = (("seq", 8 * 128), ("seq", 128), 128, 1)
        self.assertEqual(config["q_stride"], query_stride)
        self.assertEqual(config["o_stride"], query_stride)
        self.assertEqual(
            config["k_stride"],
            (0 if kv_batch else ("seq", 2 * 128), ("seq", 128), 128, 1),
        )
        # The runtime keeps these extents and the symbolic call's KV splits.
        runtime = dict(forward.runtime)
        self.assertEqual(runtime.pop("kv_splits"), 1)
        self.assertEqual({name: config[name] for name in runtime}, runtime)
        plan = config["plan"]
        self.assertEqual(plan["decode"], decode)
        self.assertFalse(plan["paired"])
        self.assertEqual(plan["q_ragged"], not decode)
        # The heads interleaved per CTA group divide the static head count.
        self.assertEqual(plan["heads_per_group"], 2 if decode else 8)
        guards = {str(guard.expr) for guard in graph.sizevars.shape_env.guards}
        self.assertIn(f"{seq_q} < 128" if decode else f"{seq_q} >= 128", guards)
        # B only meets thresholds.
        self.assertTrue(
            all(
                str(batch) not in guard or any(op in guard for op in "<>")
                for guard in guards
            )
        )

    def test_symbolic_scale_reads_no_runtime_size(self):
        graph, (seq_q, seq_kv, head_dim, number) = _symbolic_graph(1000, 900, 128, 64)
        query = _symbolic_node([2, 8, seq_q, head_dim])
        key = _symbolic_node([2, 2, seq_kv, head_dim])
        with V.set_graph_handler(graph):
            # The head dim and a symbolic int argument are specialized.
            for scale, expected in (
                (1 / sympy.sqrt(head_dim), 128**-0.5),
                (1 / sympy.sqrt(number), 64**-0.5),
            ):
                value, reason = flex_flydsl_attention._static_scale(scale, query, key)
                self.assertEqual(reason, "")
                self.assertAlmostEqual(value, expected)
            # Sequence sizes stay dynamic rather than being specialized silently.
            for size in (seq_q, seq_kv):
                value, reason = flex_flydsl_attention._static_scale(
                    1 / sympy.sqrt(size), query, key
                )
                self.assertIsNone(value)
                self.assertIn("sequence size", reason)
        guards = {str(guard.expr) for guard in graph.sizevars.shape_env.guards}
        self.assertFalse(
            any(str(size) in guard for guard in guards for size in (seq_q, seq_kv))
        )

    @parametrize("block_list", [False, True])
    def test_symbolic_sizes_reach_the_backward_at_runtime(self, block_list):
        from flykernels.flex_attention.plan import backward_plan
        from flykernels.flex_attention.target import GFX950_LIMITS

        graph, (batch, seq_q, seq_kv) = _symbolic_graph(3, 1000, 1500)
        inputs = _symbolic_forward_inputs(batch, seq_q, seq_kv)
        inputs["fw_subgraph"] = inputs.pop("subgraph")
        for name in ("logsumexp", "max_scores"):
            inputs.pop(name)
        inputs.update(
            out=_symbolic_node([batch, 8, seq_q, 128]),
            grad_out=_symbolic_node([batch, 8, seq_q, 128]),
            grad_logsumexp=None,
            block_mask_is_dense=not block_list,
        )
        with (
            V.set_graph_handler(graph),
            _as_gfx950(),
        ):
            config, reason = _get_flydsl_flex_attention_backward_config(**inputs)
            self.assertEqual(reason, "")
            shape_env = graph.sizevars.shape_env
            sizes = [
                shape_env.create_symintnode(s, hint=None)
                for s in (batch, seq_q, seq_kv)
            ]
            plan = backward_plan(
                batch_size=sizes[0],
                num_heads=8,
                num_kv_heads=2,
                sequence_length=sizes[1],
                kv_sequence_length=sizes[2],
                qk_head_dim=128,
                value_head_dim=128,
                mask_traversal="block_list" if block_list else "unmasked",
                workspace_element_bytes=4,
                strides=(_specs([inputs["query"]])[0].stride,) * 8,
                dq_partitions=8,
                target=GFX950_LIMITS,
            )
        kwargs = config.config.kwargs
        self.assertEqual(
            [
                kwargs[name]
                for name in ("batch_size", "sequence_length", "kv_sequence_length")
            ],
            [None, None, None],
        )
        self.assertIsNone(kwargs["max_partial_blocks"])
        self.assertEqual((kwargs["num_heads"], kwargs["num_kv_heads"]), (8, 2))
        self.assertEqual(config.config.runtime["plan"], kwargs["plan"])
        # The slot count is fixed for any Sk: only block lists add into zeroed slots.
        self.assertEqual(plan["dq_partitions"], 8)
        self.assertEqual(plan["dq_accumulates"], block_list)
        self.assertTrue(plan["q_ragged"])
        self.assertEqual((plan["workspace_head_group"], plan["cta_head_group"]), (8, 2))

    def test_unrealized_metadata_is_rejected(self):
        inputs = _supported_fake_forward_inputs()
        with (
            V.set_graph_handler(_fake_graph()),
            mock.patch.object(
                inputs["kv_indices"], "get_stride", side_effect=NotImplementedError
            ),
            mock.patch.object(
                flex_flydsl_forward_template, "maybe_append_choice"
            ) as append,
        ):
            config, reason = maybe_append_flydsl_forward_choice(
                [], layout=mock.Mock(), **inputs
            )
        self.assertIsNone(config)
        self.assertIn("requires backed tensor and BlockMask dimensions", reason)
        append.assert_not_called()

    def test_unavailable_forward_raises_before_lowering(self):
        with (
            mock.patch.object(
                flydsl_kernels, "unavailable_reason", return_value="no runtime"
            ),
            mock.patch.object(flex_flydsl_attention, "is_noop_block_mask") as dense,
            self.assertRaisesRegex(
                RuntimeError, "flex kernels are unavailable: no runtime.*'TRITON'"
            ),
        ):
            flex_flydsl_attention.create_flydsl_flex_attention_kernel(
                **dict.fromkeys(
                    inspect.signature(
                        flex_flydsl_attention.create_flydsl_flex_attention_kernel
                    ).parameters
                )
            )
        dense.assert_not_called()

    def test_unavailable_backward_raises_before_allocation(self):
        with (
            mock.patch.object(
                flydsl_kernels, "unavailable_reason", return_value="no runtime"
            ),
            mock.patch.object(flex_flydsl_backward, "empty_strided") as allocate,
            self.assertRaisesRegex(
                RuntimeError, "flex kernels are unavailable: no runtime.*'TRITON'"
            ),
        ):
            flex_flydsl_backward.create_flydsl_flex_attention_backward_kernel(
                None, None, None, None, None, None, None, 1.0, 128, 128
            )
        allocate.assert_not_called()

    def test_missing_flykernels_error_says_to_install_it(self):
        flydsl_kernels.unavailable_reason.cache_clear()
        try:
            with (
                mock.patch.object(flydsl_utils, "runtime_available", return_value=True),
                mock.patch.dict(sys.modules, {"flykernels.flex_attention": None}),
            ):
                reason = flydsl_kernels.unavailable_reason()
        finally:
            flydsl_kernels.unavailable_reason.cache_clear()
        self.assertIn("pip install flykernels", reason)
        self.assertIn(reason, flydsl_kernels.unavailable_error(reason))

    def test_backend_tuple_drops_unavailable_flydsl_with_warning(self):
        from torch._inductor.kernel.flex.flex_attention import (
            _sanitize_kernel_options_for_triton,
        )

        options = {"BACKEND": ("FLYDSL", "TRITON"), "FLYDSL_SPLIT_KV": True}
        with (
            mock.patch.object(
                flydsl_kernels, "unavailable_reason", return_value="no flykernels"
            ),
            self.assertWarnsRegex(UserWarning, "dropping FLYDSL.*no flykernels"),
        ):
            sanitized, backend = _sanitize_kernel_options_for_triton(options)
        self.assertEqual((sanitized, backend), ({}, "TRITON"))

        with (
            mock.patch.object(flydsl_kernels, "unavailable_reason", return_value=None),
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("error")
            sanitized, backend = _sanitize_kernel_options_for_triton(options)
            self.assertEqual(
                (sanitized, backend), ({"FLYDSL_SPLIT_KV": True}, "FLYDSL")
            )
            # A deserialized export graph carries the tuple as a list.
            _, backend = _sanitize_kernel_options_for_triton(
                {"BACKEND": ["FLYDSL", "TRITON"]}
            )
            self.assertEqual(backend, "FLYDSL")

    def test_backend_tuple_is_validated(self):
        from torch.nn.attention.flex_attention import _apply_kernel_options

        q = torch.empty(1, 1, 128, 64)
        options = _apply_kernel_options(
            q, q, q, False, {"BACKEND": ["FLYDSL", "AUTO"], "FLYDSL_SPLIT_KV": 2}
        )
        self.assertEqual(options["BACKEND"], ("FLYDSL", "AUTO"))
        self.assertEqual(options["FLYDSL_SPLIT_KV"], 2)
        for backend, error in (
            (("FLYDSL", "NOPE"), "Invalid BACKEND value 'NOPE'"),
            (("FLYDSL",), "two or more distinct"),
            (("FLYDSL", "FLYDSL"), "two or more distinct"),
            (("FLYDSL", "FLASH"), "FLASH' cannot be part of a BACKEND tuple"),
        ):
            with (
                self.subTest(backend=backend),
                self.assertRaisesRegex(ValueError, error),
            ):
                _apply_kernel_options(q, q, q, False, {"BACKEND": backend})

    @parametrize(
        "seq_q,seq_kv,constant",
        _cases(
            small=(1024, 2048, True),
            # A 512 x 1024 block index list is 2 MiB.
            large=(512 * 128, 1024 * 128, False),
        ),
    )
    def test_dense_metadata_constants_are_bounded(self, seq_q, seq_kv, constant):
        query, key = (
            _FakeNode(
                (1, 2, seq, 128), _contiguous_stride((1, 2, seq, 128)), device="cpu"
            )
            for seq in (seq_q, seq_kv)
        )
        graph = _fake_graph()
        graph.add_tensor_constant = mock.Mock(side_effect=lambda tensor: tensor)
        with (
            V.set_graph_handler(graph),
            mock.patch.object(flex_flydsl_attention, "full") as full,
            mock.patch.object(flex_flydsl_attention.Pointwise, "create") as create,
        ):
            metadata = flex_flydsl_attention._create_dense_metadata(query, key)
        self.assertEqual(graph.add_tensor_constant.call_count, 4 if constant else 0)
        self.assertEqual(create.call_count, 0 if constant else 1)
        if constant:
            self.assertEqual(metadata[3].shape, (1, 1, seq_q // 128, seq_kv // 128))
            self.assertFalse(full.called)

    @parametrize(
        "q_heads,kv_heads,mask_heads,error",
        _cases(
            block_mask_heads=(
                4,
                4,
                2,
                "BlockMask head dimension must be 1, KV heads or Q heads",
            ),
            kv_heads=(3, 2, 1, "Q heads divisible by KV heads"),
        ),
    )
    def test_backward_falls_back_before_rewriting_inputs(
        self, q_heads, kv_heads, mask_heads, error
    ):
        counters.clear()
        inputs = _supported_fake_backward_inputs(
            q_size=(1, q_heads, 256, 128),
            k_size=(1, kv_heads, 256, 128),
            mask_heads=mask_heads,
        )
        rewrites = (
            "maybe_realize",
            "_create_dense_metadata",
            "_pad_head_dim",
            "_require_bhsd_stride",
            "_prepare_block_mask",
            "_prepare_captures",
        )
        with contextlib.ExitStack() as stack:
            stack.enter_context(V.set_graph_handler(_fake_graph()))
            stack.enter_context(_as_gfx950())
            stack.enter_context(
                mock.patch.object(flydsl_kernels, "unavailable_reason", return_value="")
            )
            mocks = [
                stack.enter_context(mock.patch.object(flex_flydsl_backward, name))
                for name in rewrites
            ]
            logs = stack.enter_context(
                self.assertLogs(flex_flydsl_backward.perf_hint_log, "INFO")
            )
            result = flex_flydsl_backward.create_flydsl_flex_attention_backward_kernel(
                inputs["query"],
                inputs["key"],
                inputs["value"],
                inputs["out"],
                None,
                inputs["grad_out"],
                None,
                1.0,
                128,
                128,
                fw_subgraph=inputs["fw_subgraph"],
                mask_graph=inputs["mask_graph"],
                kv_num_blocks=inputs["kv_num_blocks"],
                kv_indices=inputs["kv_indices"],
                full_kv_num_blocks=inputs["full_kv_num_blocks"],
                full_kv_indices=inputs["full_kv_indices"],
            )
        self.assertIsNone(result)
        for name, rewrite in zip(rewrites, mocks):
            self.assertFalse(rewrite.called, msg=f"{name} ran before the fallback")
        self.assertEqual(counters["inductor"]["flydsl_flex_bwd_fallback"], 1)
        self.assertIn(error, "\n".join(logs.output))

    @parametrize(
        "case,expected",
        _cases(
            unbacked=("unbacked", "requires backed sizes"),
            # Reasons of FlyDSL's backward_config reach the log too.
            kv_mismatch=("kv_mismatch", "K and V to share heads and length"),
            grad_lse_shape=("grad_lse_shape", "grad_logsumexp shape [B, Hq, Sq]"),
            block_size=("block_size", "positive sparse Q/KV block sizes"),
        ),
    )
    def test_backward_falls_back_before_rewrites(self, case, expected):
        counters.clear()
        inputs = _supported_fake_backward_inputs()
        block_sizes = (128, 128)
        if case == "unbacked":
            shape = (1, 2, sympy.Symbol("u0", integer=True, positive=True), 128)
            inputs["query"] = _FakeNode(shape, _contiguous_stride(shape), numel=0)
        elif case == "kv_mismatch":
            shape = (1, 2, 128, 128)
            inputs["value"] = _FakeNode(shape, _contiguous_stride(shape))
        elif case == "grad_lse_shape":
            inputs["grad_logsumexp"] = inputs["out"]
        else:
            block_sizes = (0, 128)
        with (
            V.set_graph_handler(_fake_graph()),
            _as_gfx950(),
            mock.patch.object(flydsl_kernels, "unavailable_reason", return_value=""),
            mock.patch.object(flex_flydsl_backward, "maybe_realize") as realize,
            self.assertLogs(flex_flydsl_backward.perf_hint_log, "INFO") as logs,
        ):
            result = flex_flydsl_backward.create_flydsl_flex_attention_backward_kernel(
                inputs["query"],
                inputs["key"],
                inputs["value"],
                inputs["out"],
                None,
                inputs["grad_out"],
                inputs["grad_logsumexp"],
                1.0,
                *block_sizes,
                fw_subgraph=inputs["fw_subgraph"],
                mask_graph=inputs["mask_graph"],
                kv_num_blocks=inputs["kv_num_blocks"],
                kv_indices=inputs["kv_indices"],
                full_kv_num_blocks=inputs["full_kv_num_blocks"],
                full_kv_indices=inputs["full_kv_indices"],
            )
        self.assertIsNone(result)
        realize.assert_not_called()
        self.assertEqual(counters["inductor"]["flydsl_flex_bwd_fallback"], 1)
        self.assertIn(expected, "\n".join(logs.output))

    def test_late_backward_fallback_freezes_nothing(self):
        counters.clear()
        inputs = _supported_fake_backward_inputs()
        captures = [mock.Mock(), mock.Mock()]
        with contextlib.ExitStack() as stack:
            stack.enter_context(V.set_graph_handler(_fake_graph()))
            stack.enter_context(_as_gfx950())
            stack.enter_context(_fused_backward())
            patch = functools.partial(mock.patch.object, flex_flydsl_backward)
            stack.enter_context(
                mock.patch.object(flydsl_kernels, "unavailable_reason", return_value="")
            )
            stack.enter_context(patch("maybe_realize", side_effect=lambda x: x))
            stack.enter_context(
                patch("_require_bhsd_stride", side_effect=lambda x, **kwargs: x)
            )
            stack.enter_context(
                patch("contiguous_block_mask_metadata", side_effect=lambda *x: x)
            )
            stack.enter_context(
                patch(
                    "_prepare_block_mask",
                    side_effect=lambda q, k, lists, *sizes, **kwargs: (
                        *lists,
                        *sizes,
                        None,
                    ),
                )
            )
            stack.enter_context(
                patch(
                    "_get_flydsl_flex_attention_backward_config",
                    return_value=(None, "late reason"),
                )
            )
            stack.enter_context(
                mock.patch.object(
                    flex_flydsl_attention, "maybe_realize", side_effect=lambda x: x
                )
            )
            stack.enter_context(
                mock.patch.object(
                    flex_flydsl_attention,
                    "prepare_flydsl_mask_captures",
                    side_effect=lambda buffers, *args: buffers,
                )
            )
            freezes = [
                stack.enter_context(mock.patch.object(module, "freeze_irnodes"))
                for module in (flex_flydsl_attention, flex_flydsl_backward)
            ]
            logs = stack.enter_context(
                self.assertLogs(flex_flydsl_backward.perf_hint_log, "INFO")
            )
            result = flex_flydsl_backward.create_flydsl_flex_attention_backward_kernel(
                inputs["query"],
                inputs["key"],
                inputs["value"],
                inputs["out"],
                None,
                inputs["grad_out"],
                None,
                1.0,
                128,
                128,
                fw_subgraph=inputs["fw_subgraph"],
                mask_graph=inputs["mask_graph"],
                score_mod_other_buffers=captures[:1],
                mask_mod_other_buffers=captures[1:],
                kv_num_blocks=inputs["kv_num_blocks"],
                kv_indices=inputs["kv_indices"],
                full_kv_num_blocks=inputs["full_kv_num_blocks"],
                full_kv_indices=inputs["full_kv_indices"],
            )
        self.assertIsNone(result)
        for freeze in freezes:
            freeze.assert_not_called()
        self.assertEqual(counters["inductor"]["flydsl_flex_bwd_fallback"], 1)
        self.assertIn("late reason", "\n".join(logs.output))


class _FlyDSLFlexAttentionRuntimeMixin:
    def _require_runtime(self):
        if not _has_gfx950_flydsl():
            self.skipTest("requires gfx950 and a built FlyDSL runtime")

    def _assert_close_to_fp64(self, actual, reference, golden, *, atol, rtol):
        """``actual`` is within ``atol``/``rtol`` of the fp64 ``golden``, plus
        twice the low-precision ``reference``'s error at each element up to
        that tolerance again, and about as accurate as ``reference`` overall."""
        # bf16 matmuls can leave outputs silently wrong on gfx950, so a bf16
        # result only scales the error bound.
        for name, tensor in (("output", actual), ("reference", reference)):
            if tensor.shape != golden.shape:
                self.fail(f"{name} shape {tensor.shape} differs from {golden.shape}")
        self.assertEqual(actual.dtype, reference.dtype, msg="output dtype differs")
        golden = golden.double()
        self.assertFalse(golden.isnan().any(), "the fp64 reference has NaNs")
        self.assertEqual(
            actual.isfinite(), golden.isfinite(), msg="non-finite elements differ"
        )
        finite = golden.isfinite()
        self.assertEqual(actual.double()[~finite], golden[~finite])
        error = (actual.double() - golden)[finite]
        reference_error = (reference.double() - golden)[finite]
        tolerance = atol + rtol * golden[finite].abs()
        excess = error.abs() - (
            tolerance + torch.minimum(2 * reference_error.abs(), tolerance)
        )
        if not (excess <= 0).all():
            self.fail(f"error exceeds its bound by up to {excess.max().item()}")
        self.assertLessEqual(
            error.norm().item(),
            1.5 * reference_error.norm().item() + 1e-3 * golden[finite].norm().item(),
            "error norm exceeds its bound",
        )

    def _compare_forward(
        self,
        query,
        key,
        value,
        *,
        block_mask=None,
        reference_block_mask=None,
        reference_options=None,
        scale=None,
        enable_gqa=False,
        return_aux=False,
        score_mod=None,
        flydsl_options=None,
        atol=0.03,
    ):
        """``reference_options``/``flydsl_options``: Triton/FlyDSL kernel options;
        ``atol`` bounds the output's error."""

        def run(q, k, v, backend, selected_mask):
            options = {"TRITON": reference_options, "FLYDSL": flydsl_options}.get(
                backend
            )
            kwargs = {
                "block_mask": selected_mask,
                "enable_gqa": enable_gqa,
                "kernel_options": (
                    None if backend is None else {"BACKEND": backend, **(options or {})}
                ),
                "score_mod": score_mod,
            }
            if scale is not None:
                kwargs["scale"] = scale
            if return_aux:
                kwargs["return_aux"] = AuxRequest(lse=True, max_scores=True)
            return flex_attention(q, k, v, **kwargs)

        with _forward_configs() as configs:
            actual, code = run_and_get_code(
                torch.compile(
                    lambda q, k, v: run(q, k, v, "FLYDSL", block_mask),
                    fullgraph=True,
                ),
                query,
                key,
                value,
            )
        selected_mask = (
            reference_block_mask if reference_block_mask is not None else block_mask
        )
        expected, reference_code = run_and_get_code(
            torch.compile(
                lambda q, k, v: run(q, k, v, "TRITON", selected_mask),
                fullgraph=True,
            ),
            query,
            key,
            value,
        )
        golden = run(
            *(t.double() for t in (query, key, value)),
            None,
            _with_listed_blocks(selected_mask),
        )
        torch.cuda.synchronize()
        self.assertIn(_FUSED_FORWARD, "\n".join(code))
        self.assertNotIn(_FUSED_FORWARD, "\n".join(reference_code))
        if (flydsl_options or {}).get("FLYDSL_SPLIT_KV"):
            self.assertGreater(configs[-1].kv_splits, 1)

        if not return_aux:
            self._assert_close_to_fp64(actual, expected, golden, atol=atol, rtol=0.02)
            return actual

        output, aux = actual
        reference, reference_aux = expected
        golden, golden_aux = golden
        self._assert_close_to_fp64(output, reference, golden, atol=atol, rtol=0.02)
        for name in ("lse", "max_scores"):
            self._assert_close_to_fp64(
                getattr(aux, name),
                getattr(reference_aux, name),
                getattr(golden_aux, name),
                atol=0.03,
                rtol=0.01,
            )
        return output, aux

    def _compare_backward(
        self,
        query,
        key,
        value,
        *,
        block_mask,
        dq_accum_fp32,
        fp64_mask_mod=None,
        score_mod=None,
        grad_lse=False,
        expand_kv=False,
        reference_block_mask=None,
        reference_options=None,
        flydsl_options=None,
        split=False,
    ):
        """``expand_kv`` expands a batch-1 K/V to the query batch in the graph;
        the Triton reference runs on ``reference_block_mask`` (else
        ``block_mask``) with kernel options ``reference_options``, FlyDSL with
        ``flydsl_options``. FlyDSL takes the split backward with ``split``, else
        the fused one. Returns the FlyDSL Q/K/V gradients."""
        torch.manual_seed(24)
        grad_output = torch.randn(
            *query.shape[:3], value.size(-1), device=query.device, dtype=query.dtype
        )
        grad_logsumexp = torch.randn(*query.shape[:3], device=query.device)
        enable_gqa = query.size(1) != key.size(1)

        def run(backend):
            """A None ``backend`` runs eagerly on fp64 inputs."""
            dtype = torch.float64 if backend is None else query.dtype
            inputs = tuple(
                tensor.detach().to(dtype, copy=True).requires_grad_()
                for tensor in (query, key, value)
            )
            kernel_options = None if backend is None else {"BACKEND": backend}
            selected_mask = block_mask
            if backend == "FLYDSL":
                kernel_options["bwd_FLYDSL_DQ_ACCUM_FP32"] = dq_accum_fp32
                if split is not None:
                    kernel_options["FLYDSL_SPLIT_BACKWARD"] = split
                kernel_options.update(flydsl_options or {})
            elif reference_block_mask is not None:
                selected_mask = reference_block_mask
            if backend == "TRITON":
                kernel_options.update(reference_options or {})
            elif backend is None:
                selected_mask = _with_listed_blocks(selected_mask)

            def attention(q, k, v):
                if expand_kv:
                    k, v = (t.expand(q.size(0), -1, -1, -1) for t in (k, v))
                return flex_attention(
                    q,
                    k,
                    v,
                    score_mod=score_mod,
                    block_mask=selected_mask,
                    enable_gqa=enable_gqa,
                    kernel_options=kernel_options,
                    return_aux=AuxRequest(lse=True) if grad_lse else None,
                )

            compiled = torch.compile(
                attention,
                fullgraph=True,
                backend="eager" if backend is None else "inductor",
            )
            with DeterministicGuard(backend == "FLYDSL"), _forward_configs() as configs:
                result, code = run_and_get_code(compiled, *inputs)
                if grad_lse:
                    output, aux = result
                    outputs = (output, aux.lse)
                    grads = (grad_output.to(dtype), grad_logsumexp.to(aux.lse.dtype))
                else:
                    output, outputs, grads = result, result, grad_output.to(dtype)
                _, backward_code = run_and_get_code(
                    lambda: torch.autograd.backward(outputs, grads)
                )
            return (
                output.detach(),
                tuple(t.grad.detach().clone() for t in inputs),
                "\n".join(code),
                "\n".join(backward_code),
                configs,
            )

        output, grads, code, backward_code, configs = run("FLYDSL")
        reference, reference_grads, reference_code, reference_backward_code, _ = run(
            "TRITON"
        )
        golden, golden_grads, _, _, _ = run(None)
        self.assertIn("flydsl_fused_", code)
        self.assertNotIn("flydsl_fused_", reference_code)
        if (flydsl_options or {}).get("FLYDSL_SPLIT_KV"):
            self.assertGreater(configs[-1].kv_splits, 1)
        self.assertRegex(backward_code, r"flydsl_fused_\w*flex_attention_backward_")
        self.assertEqual("build_split_bwd_dq" in backward_code, bool(split))
        self.assertEqual("build_split_bwd_dkdv" in backward_code, bool(split))
        self.assertNotIn("flydsl_fused_", reference_backward_code)
        if flydsl_options:
            self.assertEqual(
                "'single_pass': True" in backward_code,
                bool(flydsl_options.get("bwd_FLYDSL_WIDE_SINGLE_PASS")),
            )
        self._assert_close_to_fp64(output, reference, golden, atol=0.03, rtol=0.02)
        self.assertEqual(len(grads), 3)
        self.assertEqual(len(reference_grads), 3)
        self.assertEqual(len(golden_grads), 3)
        for grad, reference_grad, golden_grad in zip(
            grads, reference_grads, golden_grads, strict=True
        ):
            self._assert_close_to_fp64(
                grad, reference_grad, golden_grad, atol=0.04, rtol=0.03
            )
        if fp64_mask_mod is not None:
            expected = _attention_grads_fp64(
                query, key, value, grad_output, fp64_mask_mod
            )
            for grad, reference_grad, expected_grad in zip(
                grads, reference_grads, expected
            ):
                error = (grad.double() - expected_grad).norm()
                reference_error = (reference_grad.double() - expected_grad).norm()
                # FlyDSL must be about as accurate as Triton against fp64.
                self.assertLess(
                    error.item(),
                    1.5 * reference_error.item() + 1e-3 * expected_grad.norm().item(),
                )
        return grads

    def _compare_created_mask(
        self,
        mask_mod,
        *,
        device,
        batch=1,
        q_heads=2,
        kv_heads=None,
        seq=256,
        seq_kv=None,
        qk_dim=128,
        v_dim=128,
        seed=0,
        transposed=False,
        mask_heads=1,
        scale=None,
        return_aux=False,
    ):
        query, key, value = _make_qkv(
            device=device,
            batch=batch,
            q_heads=q_heads,
            kv_heads=kv_heads,
            seq_q=seq,
            seq_kv=seq_kv,
            qk_dim=qk_dim,
            v_dim=v_dim,
            seed=seed,
            transposed=transposed,
        )
        block_mask = create_block_mask(
            mask_mod,
            batch,
            mask_heads,
            seq,
            seq if seq_kv is None else seq_kv,
            device=device,
            BLOCK_SIZE=128,
        )
        return self._compare_forward(
            query,
            key,
            value,
            block_mask=block_mask,
            scale=scale,
            enable_gqa=kv_heads is not None and kv_heads != q_heads,
            return_aux=return_aux,
        )


_PARITY_BATCH, _PARITY_HEADS, _PARITY_SEQ = 2, 4, 256


class TestFlyDSLFlexAttentionLowering(TestCase):
    @parametrize(
        "shape,device,reason",
        [
            subtest(((2,), "cuda", "is not scalar-lowered"), name="multi_element"),
            subtest(((1,), "cpu", "must live on the attention device"), name="cpu"),
        ],
    )
    def test_mask_lowering_rejects_direct_capture(self, shape, device, reason):
        indices = tuple(torch.tensor(0, dtype=torch.int32) for _ in range(4))
        graph_module = make_fx(lambda b, h, q, kv, w: q - kv < w)(
            *indices, torch.tensor(8, dtype=torch.int32)
        )
        capture = _FakeNode(shape, (1,), dtype=torch.int32, device=device)
        with V.set_graph_handler(_fake_graph()):
            program, message = lower_flydsl_mask_graph(graph_module, (capture,))
        self.assertIsNone(program)
        self.assertIn(reason, message)

    @parametrize(
        "input_kwargs,expected",
        [
            subtest(
                (
                    {},
                    (64, 4, 512, 1024, 128, 128, 1),
                ),
                name="bf16_gqa",
            ),
            subtest(
                (
                    {
                        "q_size": (1, 16, 256, 192),
                        "k_size": (1, 16, 256, 192),
                        "v_size": (1, 16, 256, 128),
                        "index_width": 1,
                        "mask_fn": lambda b, h, q, kv: q >= kv,
                    },
                    (16, 16, 256, 256, 192, 128, 1),
                ),
                name="qk192_v128",
            ),
            subtest(
                (
                    {
                        "q_size": (32, 64, 4, 128),
                        "k_size": (32, 4, 8192, 128),
                        "mask_heads": 4,
                        "index_width": 16,
                        "mask_fn": lambda b, h, q, kv: q + 8188 >= kv,
                    },
                    (64, 4, 4, 8192, 128, 128, 4),
                ),
                name="gqa_decode_q4",
            ),
        ],
    )
    def test_appends_supported_choices(self, input_kwargs, expected):
        keys = (
            "num_q_heads",
            "num_kv_heads",
            "seq_q",
            "seq_kv",
            "qk_head_dim",
            "v_head_dim",
            "block_mask_heads",
        )
        config, reason = _fake_choice_result(
            _supported_fake_forward_inputs(**input_kwargs)
        )
        self.assertIsNotNone(config, reason)
        kwargs = config.kwargs
        self.assertEqual(tuple(kwargs[key] for key in keys), expected)
        self.assertTrue(kwargs["mask_program"])
        self.assertEqual(kwargs["sparse_q_block_size"], 128)
        self.assertEqual(kwargs["sparse_kv_block_size"], 128)

    @parametrize(
        "input_kwargs,overrides,expected_reason",
        [
            subtest(
                (
                    {},
                    {"kv_num_blocks": _FakeNode([1, 1, 4], [4, 4, 1], torch.float32)},
                    "requires int32 BlockMask metadata",
                ),
                name="count_dtype",
            ),
            subtest(
                (
                    {
                        "q_size": (1, 8, 256, 128),
                        "k_size": (1, 2, 256, 128),
                        "index_width": 2,
                        "mask_fn": lambda b, h, q, kv: q >= kv,
                    },
                    {"sparse_q_block_size": 256},
                    "requires BlockMask metadata that splits or merges into 128x128",
                ),
                name="q_block_size",
            ),
            subtest(
                (
                    {},
                    {"sparse_kv_block_size": 64},
                    "requires BlockMask metadata that splits or merges into 128x128",
                ),
                name="kv_block_size_64",
            ),
            subtest(
                (
                    {},
                    {"sparse_kv_block_size": 96},
                    "requires BlockMask metadata that splits or merges into 128x128",
                ),
                name="kv_block_size_96",
            ),
            subtest(
                (
                    {},
                    {"sparse_kv_block_size": 0},
                    "requires positive sparse Q/KV block sizes",
                ),
                name="kv_block_size_0",
            ),
            subtest(
                (
                    {
                        "q_size": (32, 64, 4, 128),
                        "k_size": (32, 4, 8192, 128),
                        "mask_heads": 64,
                        "index_width": 16,
                        "mask_fn": lambda b, h, q, kv: q + 8188 >= kv,
                    },
                    {},
                    "requires prefill Sq >= 128",
                ),
                name="decode_per_q_head_mask",
            ),
            subtest(
                (
                    {
                        "q_size": (1, 16, 1, 128),
                        "k_size": (1, 1, 1 << 24, 128),
                        "mask_heads": 1,
                        "index_width": 16,
                        "mask_fn": lambda b, h, q, kv: q + (1 << 24) - 1 >= kv,
                    },
                    {},
                    "requires every per-head tensor slice to be smaller than 4 GiB",
                ),
                name="four_gib_head_slice",
            ),
            subtest(
                (
                    {
                        "q_size": (1, 8, 256, 128),
                        "k_size": (1, 8, 256, 128),
                        "dtype": torch.float32,
                    },
                    {},
                    "supports BF16 and FP16 only",
                ),
                name="dtype",
            ),
        ],
    )
    def test_unsupported_choices_fall_back(
        self, input_kwargs, overrides, expected_reason
    ):
        inputs = _supported_fake_forward_inputs(**input_kwargs)
        inputs.update(overrides)
        kwargs, reason = _fake_choice_result(inputs)
        self.assertIsNone(kwargs)
        self.assertIn(expected_reason, reason)

    def test_identity_score_mod_passes_no_subgraph(self):
        config, kwargs, reason = _forward_choice(_supported_fake_forward_inputs())
        self.assertIsNotNone(config, reason)
        self.assertFalse(kwargs["HAS_SCORE_MOD"])
        self.assertNotIn("subgraphs", kwargs)

    @parametrize("score_mod", [False, True])
    def test_fp16_accepts_large_scale(self, score_mod):
        inputs = _supported_fake_forward_inputs(
            q_size=(1, 8, 256, 128), k_size=(1, 8, 256, 128), dtype=torch.float16
        )
        inputs["scale"] = 0.7
        if score_mod:
            inputs["subgraph"] = SimpleNamespace(
                graph_module=torch.fx.symbolic_trace(
                    lambda score, b, h, q, kv: score * 2
                )
            )
            inputs["subgraph_buffer"] = object()
        kwargs, reason = _fake_choice_result(inputs)
        self.assertIsNotNone(kwargs, reason)
        self.assertEqual(kwargs.kwargs["dtype"], "fp16")
        self.assertEqual(kwargs.kwargs["scale"], 0.7)


_MOD_RENDER_TEMPLATE = """{{gen_defines()}}
def _score_mod(score, b, h, q_idx, kv_idx, aux):
    {{ modification(
        subgraph_number=0,
        output_name="score_out",
        score="score",
        b="b",
        h="h",
        m="q_idx",
        n="kv_idx",
    ) | indent_except_first(1) }}
    return score_out
{% if JOINT %}
def _joint_mod(score, b, h, q_idx, kv_idx, grad_score, aux):
    {{ modification(
        subgraph_number=1,
        output_name="grad_out",
        score="score",
        b="b",
        h="h",
        m="q_idx",
        n="kv_idx",
        grad_score_mod="grad_score",
    ) | indent_except_first(1) }}
    return grad_out
{% endif %}
MOD_KEY = "{{ mod_key() }}"
AUX_SLOTS = {{ aux_slots() }}
"""


def _trace_mod(fn, captures, *, joint=False):
    from torch._dynamo._trace_wrapped_higher_order_op import TransformGetItemToIndex

    example = [torch.zeros((), dtype=torch.bfloat16)]
    example += [torch.zeros((), dtype=torch.int32) for _ in range(4)]
    if joint:
        example.append(torch.zeros((), dtype=torch.bfloat16))
    captures = [
        torch.zeros(capture[0], dtype=_capture_dtype(capture)) for capture in captures
    ]

    def joint_fn(score, b, h, m, n, grad, *buffers):
        score = score.detach().requires_grad_()
        with torch.enable_grad():
            out = fn(score, b, h, m, n, *buffers)
        return torch.autograd.grad(out, score, grad)[0]

    from torch._inductor.decomposition import select_decomp_table

    with TransformGetItemToIndex():
        return make_fx(
            joint_fn if joint else fn, decomposition_table=select_decomp_table()
        )(*example, *captures)


def _capture_dtype(capture):
    return capture[2] if len(capture) > 2 else torch.float32


def _render_mod(fn, captures=(), *, joint=False):
    """Render a score_mod (and its joint) for ``(size, stride[, dtype])`` captures."""
    from torch._inductor.codegen.flydsl.flydsl_flex_kernel import FlyDSLFlexTemplate
    from torch._inductor.graph import GraphLowering
    from torch._inductor.ir import Buffer, FixedLayout, InputBuffer, TensorBox
    from torch._inductor.kernel.flex.common import (
        build_subgraph_module_buffer,
        create_placeholder,
    )

    template = FlyDSLFlexTemplate(name="flydsl_mod_render", source=_MOD_RENDER_TEMPLATE)
    device = torch.device("cpu")
    graph = GraphLowering(make_fx(lambda: torch.zeros(2, 3))())
    with V.set_graph_handler(graph):
        placeholders = [
            create_placeholder(name, dtype, device)
            for name, dtype in (
                ("score", torch.bfloat16),
                ("b", torch.int32),
                ("h", torch.int32),
                ("m", torch.int32),
                ("n", torch.int32),
            )
        ]
        buffers = [
            TensorBox.create(
                InputBuffer(
                    name=f"capture{index}",
                    layout=FixedLayout(
                        device,
                        _capture_dtype(capture),
                        list(capture[0]),
                        list(capture[1]),
                    ),
                )
            )
            for index, capture in enumerate(captures)
        ]
        subgraphs = [
            build_subgraph_module_buffer(
                placeholders + buffers, _trace_mod(fn, captures)
            )
        ]
        if joint:
            subgraphs.append(
                build_subgraph_module_buffer(
                    placeholders
                    + [create_placeholder("grad_score_mod", torch.bfloat16, device)]
                    + buffers,
                    _trace_mod(fn, captures, joint=True),
                )
            )
        output = Buffer(
            name="buf_out", layout=FixedLayout(device, torch.float32, [1], [1])
        )
        kernel = template.kernel_type(
            kernel_name="flydsl_mod_render",
            input_nodes=[],
            output_node=output,
            subgraphs=subgraphs,
            aux_buffers=[buffer.data.data for buffer in buffers],
        )
        return kernel, kernel.render(template.template, JOINT=joint).finalize_all()


def _alibi_mod(score, b, h, q_idx, kv_idx):
    return score + (kv_idx - q_idx) * (h + 1) * 0.125


def _softcap_mod(score, b, h, q_idx, kv_idx):
    return 30.0 * torch.tanh(score / 30.0)


def _relative_position_mod(score, b, h, q_idx, kv_idx):
    return score + (q_idx - kv_idx).abs() * -0.0625


def _relative_bias_table_mod(score, b, h, q_idx, kv_idx, table):
    return score + table[h, q_idx - kv_idx + 255]


def _captured_bias_mod(score, b, h, q_idx, kv_idx, bias):
    return score + bias[b, h, q_idx, kv_idx]


def _head_slope_mod(score, b, h, q_idx, kv_idx, slopes):
    return score + slopes[h] * (kv_idx - q_idx)


_DIRECTIONS = [subtest(False, name="forward"), subtest(True, name="backward")]
_RUNTIME_SCORE_MODS = (
    "alibi",
    "softcap",
    "relative_position",
    "relative_bias_table",
    "relative_bias_table_bf16",
    "captured_bias",
    "head_slopes",
    "narrow_int_casts",
    "bool_order",
)


def _runtime_score_mod(name, device, *, heads, seq, batch=1):
    torch.manual_seed(7)
    if name == "alibi":
        return _alibi_mod
    if name == "softcap":
        return _softcap_mod
    if name == "relative_position":
        return _relative_position_mod
    if name.startswith("relative_bias_table"):
        dtype = torch.bfloat16 if name.endswith("bf16") else torch.float32
        table = torch.randn(heads, 2 * seq - 1, device=device, dtype=dtype)
        return (
            lambda score, b, h, q_idx, kv_idx: score
            + table[h, q_idx - kv_idx + seq - 1]
        )
    if name == "captured_bias":
        bias = torch.randn(batch, heads, seq, seq, device=device)
        return lambda score, b, h, q_idx, kv_idx: score + bias[b, h, q_idx, kv_idx]
    if name == "head_slopes":
        slopes = torch.rand(heads, device=device)
        return lambda score, b, h, q_idx, kv_idx: score + slopes[h] * (kv_idx - q_idx)
    if name == "narrow_int_casts":
        # The products overflow int8, int16 and uint8, so the casts must wrap.
        return lambda score, b, h, q_idx, kv_idx: score + 0.01 * (
            ((q_idx - kv_idx) * 37).to(torch.int8)
            + (q_idx * kv_idx).to(torch.int16) / 256
            + (kv_idx * 3).to(torch.uint8)
            - torch.relu(q_idx - kv_idx) / 8
        )
    if name == "bool_order":
        # Ordered compares and min/max of two bools, where False < True.
        return lambda score, b, h, q_idx, kv_idx: score + (
            ((q_idx >= kv_idx) > (h == 0)).to(score.dtype)
            - torch.minimum(q_idx >= kv_idx, h != 0).to(score.dtype)
            + torch.maximum(q_idx < kv_idx, h == 1).to(score.dtype)
        )
    raise AssertionError(name)


_SCORE_MOD_SHAPES = {
    "gqa": {"q_heads": 8, "kv_heads": 2},
    "mqa": {"q_heads": 4, "kv_heads": 1},
    "cross": {"seq_kv": 512},
}


# Paired with alternating forward and backward directions; only the forward
# checks the LSE of empty rows.
_RAGGED_CASES = [
    subtest((1000, 1000, 2, 2, "empty_rows", None), name="1000_empty_rows"),
    subtest((1000, 1000, 4, 2, "causal", _alibi_mod), name="1000_gqa_alibi"),
    subtest(
        (333, 4097, 8, 2, "window", _softcap_mod), name="333_4097_gqa_window_softcap"
    ),
    subtest((130, 129, 2, 1, "causal", None), name="130_129_mqa_causal"),
]


_HEAD_DIM_CASES = [
    subtest(({}, "dense", None, False), name="dense"),
    subtest(({}, "causal", None, False), name="causal"),
    subtest(({"q_heads": 8, "kv_heads": 2}, "causal", None, False), name="gqa"),
    subtest(({"seq_kv": 640}, "bottom_right", None, False), name="cross"),
    subtest(({"seq_q": 1000, "seq_kv": 1300}, "window", None, False), name="ragged"),
    subtest(({"dtype": torch.float16}, "causal", None, False), name="fp16"),
    subtest(({}, "causal", _alibi_mod, False), name="alibi"),
    subtest(({"q_heads": 4, "kv_heads": 2}, "dense", _softcap_mod, True), name="dlse"),
    subtest(({"seq_q": 333, "seq_kv": 333}, "document", None, True), name="document"),
]


def _head_dim_cases(*names):
    return [case for case in _HEAD_DIM_CASES if case.name in names]


# Paired with alternating forward and backward directions.
_BLOCK_SIZE_CASES = [
    subtest(((256, 128), 1024, 1024, "causal"), name="256x128_causal"),
    subtest(((128, 256), 1000, 300, "bottom_right"), name="128x256_drops_tail"),
    subtest(((64, 128), 1000, 1100, "block_sparse_mask"), name="64x128_sparse_mask"),
    subtest(((32, 32), 1000, 1000, "document"), name="32x32_ragged_document"),
    subtest(((64, 16), 1, 4096, "block_sparse_mask"), name="64x16_sparse_decode"),
    subtest(((48, 24), 1000, 1300, "window"), name="48x24_ragged_window"),
]


def _ragged_mask_mod(kind, seq_q, seq_kv):
    offset = seq_kv - seq_q
    if kind == "dense":
        return lambda b, h, q, kv: q >= 0
    if kind == "causal":
        return lambda b, h, q, kv: q >= kv
    if kind == "empty_rows":
        return lambda b, h, q, kv: kv + 200 <= q
    if kind == "bottom_right":
        return lambda b, h, q, kv: q + offset >= kv
    if kind == "window":
        return lambda b, h, q, kv: (q + offset >= kv) & (q + offset - kv < 1000)
    if kind == "document":
        return lambda b, h, q, kv: (q // 300 == kv // 300) & (q >= kv)
    if kind == "block_sparse_mask":
        # Disagrees with the random lists of a block-sparse BlockMask.
        return lambda b, h, q, kv: (q + 2 * kv + h) % 3 != 0
    raise AssertionError(kind)


def _head_dim_case_mask(kind, seq_q, seq_kv, device):
    """The mask_mod of ``kind`` and its BlockMask, None for "dense"."""
    if kind == "document":
        document = (torch.arange(seq_q, device=device) // 120).to(torch.int32)

        def mask_mod(b, h, q, kv):
            return document[q] == document[kv]

    else:
        mask_mod = _ragged_mask_mod(kind, seq_q, seq_kv)
    if kind == "dense":
        return mask_mod, None
    return mask_mod, create_block_mask(
        mask_mod, 1, 1, seq_q, seq_kv, device=device, BLOCK_SIZE=128
    )


def _read_two_ways_mod(score, b, h, q_idx, kv_idx, positions):
    return score + positions[q_idx] - positions[kv_idx]


_BIAS_SIZE = (2, 4, 256, 256)
_BIAS_NUMEL = 2 * 4 * 256 * 256


class TestFlyDSLFlexModCodegen(TestCase):
    def test_ops_call_existing_runtime_functions(self):
        from flykernels import pointwise

        from torch._inductor.codegen.flydsl import flydsl_flex_kernel, flydsl_ops

        names = {
            f"{direction}_{fmt}"
            for direction in ("encode", "decode")
            for fmt in filter(None, flydsl_ops.BYTE_FLOATS.values())
        }
        for module in (flydsl_ops, flydsl_flex_kernel):
            source = inspect.getsource(module)
            names |= set(re.findall(r"\{RUNTIME_ALIAS\}\.(\w+)\b(?!\{)", source))
            names |= set(re.findall(r'self\._call\("(\w+)"', source))
        self.assertGreater(len(names), 12)
        missing = sorted(name for name in names if not hasattr(pointwise, name))
        self.assertEqual(missing, [])
        self.assertEqual(set(flydsl_ops.OCML_MATH), set(pointwise.OCML_MATH))

    @unittest.skipIf(
        torch.version.hip is None or not torch.cuda.is_available(),
        "flykernels is keyed with a ROCm device only",
    )
    def test_flykernels_sources_key_inductor_caches(self):
        import importlib.machinery
        import tempfile
        from pathlib import Path

        from torch._inductor import codecache

        key = codecache.flykernels_key()
        self.assertIsNotNone(key)
        self.assertEqual(codecache.CacheBase.get_system()["version"]["flykernels"], key)

        keys = []
        with tempfile.TemporaryDirectory() as root:
            spec = importlib.machinery.ModuleSpec("flykernels", None, is_package=True)
            spec.submodule_search_locations = [root]
            source = Path(root) / "plan.py"
            for text in ("A = 1\n", "A = 2\n"):
                source.write_text(text)
                codecache.flykernels_key.cache_clear()
                with mock.patch("importlib.util.find_spec", return_value=spec):
                    keys.append(codecache.flykernels_key())
        codecache.flykernels_key.cache_clear()
        self.assertNotEqual(*keys)

    @parametrize(
        "mod,captures,expected,aux_slots",
        _cases(
            alibi=(_alibi_mod, (), ["fx.Int32(q_idx)", "fx.Float32(0.125)"], ()),
            softcap=(_softcap_mod, (), ["fx.math.tanh(", " / "], ()),
            relative_position=(_relative_position_mod, (), ["abs("], ()),
            erfinv=(
                lambda score, b, h, q_idx, kv_idx: torch.special.erfinv(score),
                (),
                ["fpw.ocml('erfinv', "],
                (),
            ),
            relative_bias_table=(
                _relative_bias_table_mod,
                [((4, 511), (511, 1))],
                [".select(", "h, q_idx, kv_idx)"],
                ((0, (1, 511, 0, 0), 4 * 511),),
            ),
            relative_bias_table_bf16=(
                _relative_bias_table_mod,
                [((4, 511), (511, 1), torch.bfloat16)],
                ["h, q_idx, kv_idx)"],
                ((0, (1, 511, 0, 0), 4 * 511),),
            ),
            captured_bias=(
                _captured_bias_mod,
                [(_BIAS_SIZE, (262144, 65536, 256, 1))],
                ["aux[0](b, h, q_idx, kv_idx)"],
                ((0, (262144, 65536, 256, 1), _BIAS_NUMEL),),
            ),
            captured_bias_transposed_fp16=(
                _captured_bias_mod,
                [(_BIAS_SIZE, (262144, 65536, 1, 256), torch.float16)],
                ["aux[0](b, h, q_idx, kv_idx)"],
                ((0, (262144, 65536, 1, 256), _BIAS_NUMEL),),
            ),
            head_slopes=(
                _head_slope_mod,
                [((4,), (1,))],
                ["aux[0](b, h, q_idx, kv_idx)"],
                ((0, (0, 1, 0, 0), 4),),
            ),
            read_two_ways=(
                _read_two_ways_mod,
                [((256,), (1,))],
                ["aux[0](", "aux[1]("],
                ((0, (0, 0, 1, 0), 256), (0, (0, 0, 0, 1), 256)),
            ),
            **{
                f"{count}_tables": (
                    lambda score, b, h, q_idx, kv_idx, *tables: score
                    + sum(table[h] for table in tables),
                    [((4,), (1,))] * count,
                    [f"aux[{count - 1}](b, h, q_idx, kv_idx)"],
                    tuple((index, (0, 1, 0, 0), 4) for index in range(count)),
                )
                for count in (8, 16)
            },
        ),
    )
    def test_render(self, mod, captures, expected, aux_slots):
        kernel, source = _render_mod(mod, captures)
        self.assertIn("def _score_mod(score, b, h, q_idx, kv_idx, aux):", source)
        self.assertIn("import flykernels.pointwise as fpw", source)
        for snippet in expected:
            self.assertIn(snippet, source)
        self.assertEqual(kernel.aux_slots(), aux_slots)
        compile(source, "<flydsl_mod>", "exec")

    def test_softcap_joint(self):
        _, source = _render_mod(_softcap_mod, joint=True)
        joint = source.split("def _joint_mod", 1)[1]
        self.assertIn("grad_score", joint)
        self.assertIn("fx.math.tanh(", joint)
        compile(source, "<flydsl_mod>", "exec")

    @parametrize(
        "mod,captures,error",
        _cases(
            hypot=(
                lambda score, b, h, q_idx, kv_idx: torch.hypot(score, score - 1),
                (),
                "hypot has no FlyDSL lowering",
            ),
            int64_constant=(
                lambda score, b, h, q_idx, kv_idx: score
                + (q_idx * (1 << 33) == 0).to(score.dtype),
                (),
                "does not fit the int32",
            ),
            int64_cast=(
                lambda score, b, h, q_idx, kv_idx: score
                + (q_idx.to(torch.int64) * kv_idx % 7).to(score.dtype),
                (),
                "compute in 32 bits; got a cast to torch.int64",
            ),
            float64_cast=(
                lambda score, b, h, q_idx, kv_idx: (score.double() * 0.5).float(),
                (),
                "compute in 32 bits; got a cast to torch.float64",
            ),
        ),
    )
    def test_rejects(self, mod, captures, error):
        with self.assertRaisesRegex(NotImplementedError, error):
            _render_mod(mod, captures)

    def test_size_bindings_read_runtime_sizes(self):
        kernel = _render_mod(_softcap_mod)[0]
        graph, (batch, seq_q, seq_kv, other) = _symbolic_graph(3, 1000, 1500, 7)
        kernel.runtime_sizes = (batch, seq_q, seq_kv)
        kernel._mod_scalars = {"ks0": seq_kv - seq_q, "ks1": other, "ks2": batch}
        with V.set_graph_handler(graph):
            bindings = kernel.size_bindings("ks0 + ks1", ("b", "h", "m", "n"))
        # B, Sq and Sk stay dynamic; any other size is guarded to its hint.
        self.assertEqual(
            bindings,
            [
                "size_b, size_q, size_kv = aux.sizes",
                "ks0 = size_kv + ((-1)*size_q)",
                "ks1 = 7",
            ],
        )
        guards = {str(guard.expr) for guard in graph.sizevars.shape_env.guards}
        self.assertTrue(guards)
        self.assertFalse(
            any(str(size) in guard for guard in guards for size in (seq_q, seq_kv))
        )

    def test_mod_key(self):
        def cap50(score, b, h, q_idx, kv_idx):
            return 50.0 * torch.tanh(score / 50.0)

        key = _render_mod(_softcap_mod)[0].mod_key()
        self.assertEqual(key, _render_mod(_softcap_mod)[0].mod_key())
        self.assertNotEqual(key, _render_mod(cap50)[0].mod_key())

    def test_codegen_does_not_import_flydsl(self):
        import subprocess
        import sys

        script = (
            "import sys\n"
            "import torch._inductor.codegen.flydsl.flydsl_flex_kernel\n"
            "assert not any(m.split('.')[0] == 'flydsl' for m in sys.modules)\n"
        )
        subprocess.check_call([sys.executable, "-c", script])


class TestFlyDSLDualWaveForwardConfig(TestCase):
    @_subtests(
        "seq_kv,head_dims",
        [
            subtest((1024, (128, 128)), name="aligned"),
            subtest((1000, (128, 128)), name="tail_104"),
            subtest((1050, (128, 128)), name="tail_26"),
            subtest((1025, (128, 128)), name="tail_1"),
            subtest((1050, (64, 128)), name="tail_26_qk64_v128"),
            subtest((1000, (96, 96)), name="tail_104_d96"),
            subtest((1050, (192, 192)), name="tail_26_d192"),
            subtest((1000, (256, 128)), name="tail_104_qk256_v128"),
        ],
    )
    def test_symbolic_sizes_reach_the_dualwave_at_runtime(self, seq_kv, head_dims):
        graph, (batch, seq_q, length_kv) = _symbolic_graph(3, 1000, seq_kv)

        def bshd(heads, sequence, dim=head_dims[0]):
            size = [batch, heads, sequence, dim]
            stride = [sequence * heads * dim, dim, heads * dim, 1]
            return _FakeNode(size, stride, numel=sympy.Mul(*size))

        inputs = _dualwave_fake_inputs(
            block_mask_is_dense=True, mask_fn=lambda b, h, q, kv: q >= 0
        )
        inputs.update(
            query=bshd(8, seq_q),
            key=bshd(8, length_kv),
            value=bshd(8, length_kv, head_dims[1]),
        )
        config, reason = _dualwave_choice_result(
            inputs, graph=graph, dualwave_wide=_dualwave_wide(head_dims)
        )
        self.assertIsNotNone(config, reason)
        self.assertTrue(config.runtime_sizes)
        config = config.kwargs
        self.assertEqual(
            [config[name] for name in ("batch_size", "seq_len", "kv_seq_len")],
            [None, None, None],
        )
        qk, v = head_dims
        self.assertEqual(config["q_stride"], (("seq", 8 * qk), qk, 8 * qk, 1))
        self.assertEqual(config["o_stride"], (("seq", 8 * v), v, 8 * v, 1))
        self.assertEqual(
            config["plan"],
            {
                "mask_last_tile": seq_kv % 128 != 0,
                "mask_second_last_tile": 0 < seq_kv % 128 < 64,
            },
        )

    @_subtests("seq_kv,kv_blocks", [(1000, 32), (5000, 64)])
    def test_symbolic_block_lists_bound_the_kv_blocks(self, seq_kv, kv_blocks):
        graph, (batch, seq_q, length_kv) = _symbolic_graph(3, 1000, seq_kv)
        inputs = _dualwave_fake_inputs(
            mask_fn=lambda b, h, q, kv: (q >= kv) & (q - kv < 256)
        )
        symbolic = _symbolic_forward_inputs(batch, seq_q, length_kv, q_heads=8)

        def bshd(heads, sequence):
            size = [batch, heads, sequence, 128]
            stride = [sequence * heads * 128, 128, heads * 128, 1]
            return _FakeNode(size, stride, numel=sympy.Mul(*size))

        inputs.update(
            {
                name: symbolic[name]
                for name in (
                    "kv_num_blocks",
                    "kv_indices",
                    "full_kv_num_blocks",
                    "full_kv_indices",
                )
            },
            query=bshd(8, seq_q),
            key=bshd(8, length_kv),
            value=bshd(8, length_kv),
        )
        config, reason = _dualwave_choice_result(inputs, graph=graph)
        self.assertIsNotNone(config, reason)
        self.assertTrue(config.runtime_sizes)
        self.assertTrue(config.kwargs["block_lists"])
        self.assertEqual(config.kwargs["plan"]["kv_blocks"], kv_blocks)
        self.assertIsNone(config.kwargs["max_partial_blocks"])


class TestFlyDSLFlexAttention(_FlyDSLFlexAttentionRuntimeMixin, TestCase):
    def _dualwave_inputs(
        self,
        device,
        *,
        batch,
        q_heads,
        kv_heads,
        seq,
        causal,
        seq_kv=None,
        dtype=torch.bfloat16,
        head_dims=(128, 128),
        layout="bshd",
    ):
        """``layout``: ``bshd`` and ``bhsd`` memory, or ``bshd_gap`` and
        ``bhsd_gap`` with every row read from a twice-as-wide one."""
        seq_kv = seq if seq_kv is None else seq_kv
        query, key, value = _make_qkv(
            device=device,
            batch=batch,
            q_heads=q_heads,
            kv_heads=kv_heads,
            seq_q=seq,
            seq_kv=seq_kv,
            qk_dim=head_dims[0],
            v_dim=head_dims[1],
            seed=seq + q_heads + kv_heads,
            transposed=layout.startswith("bshd"),
            dtype=dtype,
        )
        if layout.endswith("_gap"):

            def with_gap(tensor):
                b, h, s, d = tensor.shape
                bshd = layout.startswith("bshd")
                wide = tensor.new_full(
                    (b, s, h, 2 * d) if bshd else (b, h, s, 2 * d), float("nan")
                )
                view = wide[..., :d].transpose(1, 2) if bshd else wide[..., :d]
                return view.copy_(tensor)

            query, key, value = (with_gap(t) for t in (query, key, value))
        block_mask = None
        if causal:
            block_mask = create_block_mask(
                lambda b, h, q, kv: q >= kv, None, None, seq, seq_kv, device=device
            )
        return query, key, value, block_mask

    def _run_flydsl_forward(
        self,
        query,
        key,
        value,
        block_mask,
        *,
        force_dualwave,
        requires_grad=False,
        scale=None,
        score_mod=None,
        dualwave_causal=True,
        head_slow_order=True,
    ):
        """Compile with FlyDSL autotuning; ``force_dualwave`` drops the upstream choice."""
        kernel_options = {"BACKEND": "FLYDSL"}
        if block_mask is not None and dualwave_causal:
            kernel_options["FLYDSL_DUALWAVE_CAUSAL"] = True
        if not head_slow_order:
            kernel_options["FLYDSL_HEAD_SLOW_ORDER"] = False
        if _dualwave_wide((query.size(-1), value.size(-1))):
            kernel_options["FLYDSL_DUALWAVE_WIDE"] = True

        def run(q, k, v):
            return flex_attention(
                q,
                k,
                v,
                block_mask=block_mask,
                score_mod=score_mod,
                scale=scale,
                enable_gqa=q.size(1) != k.size(1),
                kernel_options=kernel_options,
                return_aux=AuxRequest(lse=True, max_scores=True),
            )

        selected = []
        select = flex_flydsl_attention.autotune_select_algorithm

        def spy_select(name, choices, *args, **kwargs):
            selected.append([choice.name for choice in choices])
            return select(name, choices, *args, **kwargs)

        patches = [
            torch._inductor.config.patch(
                {"flydsl_enable_autotuning": True, "fx_graph_cache": False}
            ),
            mock.patch.object(
                flex_flydsl_attention, "autotune_select_algorithm", spy_select
            ),
        ]
        if force_dualwave:
            patches.append(_offer_forward_variants("dualwave"))
        inputs = (query, key, value)
        if requires_grad:
            inputs = tuple(t.detach().clone().requires_grad_() for t in inputs)
        torch._dynamo.reset()
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            (output, aux), code = run_and_get_code(
                torch.compile(run, fullgraph=True), *inputs
            )
        torch.cuda.synchronize()
        return inputs, output, aux, "\n".join(code), selected

    def _assert_matches_fp64(self, query, key, value, output, aux, causal):
        group = query.size(1) // key.size(1)
        key64 = key.double().repeat_interleave(group, dim=1)
        value64 = value.double().repeat_interleave(group, dim=1)
        scores = (query.double() @ key64.transpose(-2, -1)) * query.size(-1) ** -0.5
        if causal:
            keep = torch.ones(
                query.size(2), key.size(2), device=query.device, dtype=torch.bool
            ).tril()
            scores = scores.masked_fill(~keep, -float("inf"))
        reference = scores.softmax(-1) @ value64
        self.assertEqual(output.double(), reference, atol=0.025, rtol=0.025)
        self.assertEqual(aux.lse.double(), scores.logsumexp(-1), atol=0.025, rtol=0.01)
        self.assertEqual(
            aux.max_scores.double(), scores.amax(-1), atol=0.025, rtol=0.01
        )

    def _assert_matches_triton(self, query, key, value, output, aux, **kwargs):
        """``output`` and its LSE match Triton's and eager fp64 flex attention
        of ``query``, ``key`` and ``value`` with ``kwargs``."""
        torch._dynamo.reset()
        reference, reference_aux = torch.compile(
            lambda q, k, v: flex_attention(
                q,
                k,
                v,
                kernel_options={"BACKEND": "TRITON"},
                return_aux=AuxRequest(lse=True),
                **kwargs,
            ),
            fullgraph=True,
        )(query, key, value)
        golden, golden_aux = flex_attention(
            *(t.double() for t in (query, key, value)),
            return_aux=AuxRequest(lse=True),
            **{**kwargs, "block_mask": _with_listed_blocks(kwargs.get("block_mask"))},
        )
        self._assert_close_to_fp64(output, reference, golden, atol=0.02, rtol=0.02)
        self._assert_close_to_fp64(
            aux.lse, reference_aux.lse, golden_aux.lse, atol=0.02, rtol=0.01
        )

    def _check_dualwave_against_triton(self, device, case, head_dims=(128, 128)):
        """Run a (B, Hq, Hkv, Sq, Sk, causal, dtype) ``case`` on the dual-wave
        forward; return its code."""
        self._require_runtime()
        batch, q_heads, kv_heads, seq_q, seq_kv, causal, dtype = case
        query, key, value, block_mask = self._dualwave_inputs(
            device,
            batch=batch,
            q_heads=q_heads,
            kv_heads=kv_heads,
            seq=seq_q,
            seq_kv=seq_kv,
            causal=causal,
            dtype=dtype,
            head_dims=head_dims,
        )
        _, output, aux, code, selected = self._run_flydsl_forward(
            query, key, value, block_mask, force_dualwave=True
        )
        self.assertIn(_DUALWAVE_FORWARD, code)
        self.assertIn("dualwave", selected[0][0])
        self._assert_matches_fp64(query, key, value, output, aux, causal)
        self._assert_matches_triton(
            query,
            key,
            value,
            output,
            aux,
            block_mask=block_mask,
            enable_gqa=q_heads != kv_heads,
        )
        return code

    @parametrize(
        "case",
        [
            subtest(case, decorators=[largeTensorTest("24GB")])
            if case == "paired"
            else case
            for case in _DYNAMIC_SHAPE_CASES
        ],
    )
    @torch._inductor.config.patch({"fx_graph_cache": False})
    @torch.fx.experimental._config.patch(use_duck_shape=False)
    def test_gfx950_dynamic_shapes_match_triton(self, device, case):
        self._require_runtime()
        results, codes = _dynamic_shape_runs(case, device, "FLYDSL", True)
        graphs = _DYNAMIC_SHAPE_CASES[case][5]
        forward = _DUALWAVE_FORWARD if case == "dualwave_tail" else _FUSED_FORWARD
        _, _, _, mask, score_mod, *_ = _DYNAMIC_SHAPE_CASES[case]
        # Without a BlockMask or score_mod the backward defaults to the split one.
        backward = (
            "build_split_bwd_dq" if mask is None and not score_mod else _FUSED_BACKWARD
        )
        for builder in (forward, backward):
            self.assertEqual(
                sum(builder in code for code in codes),
                graphs,
                msg=f"{case} expected {graphs} graphs calling {builder}",
            )
        references, _ = _dynamic_shape_runs(case, device, "TRITON", False)
        goldens, _ = _dynamic_shape_runs(case, device, None, False)
        for result, reference, golden in zip(results, references, goldens, strict=True):
            for actual, expected, exact in zip(result, reference, golden, strict=True):
                self._assert_close_to_fp64(
                    actual, expected, exact, atol=0.04, rtol=0.03
                )

    @parametrize(
        *_paired(
            (
                "batch,q_heads,kv_heads,seq,head_dims",
                [
                    subtest((1, 8, 8, 16384, (128, 128)), name="mha"),
                    subtest((1, 8, 2, 16384, (64, 128)), name="gqa_qk64_v128"),
                ],
            ),
            ("kernel", ["forward", "dualwave"]),
        )
    )
    def test_gfx950_head_slow_order_is_bitwise(
        self, device, kernel, batch, q_heads, kv_heads, seq, head_dims
    ):
        self._require_runtime()
        query, key, value, _ = self._dualwave_inputs(
            device,
            batch=batch,
            q_heads=q_heads,
            kv_heads=kv_heads,
            seq=seq,
            causal=False,
            head_dims=head_dims,
        )
        runs = []
        for head_slow_order in (True, False):
            with contextlib.ExitStack() as stack:
                if kernel == "forward":
                    stack.enter_context(_offer_forward_variants("fused", "auto"))
                configs = stack.enter_context(_forward_configs())
                _, output, aux, code, _ = self._run_flydsl_forward(
                    query,
                    key,
                    value,
                    None,
                    force_dualwave=kernel == "dualwave",
                    head_slow_order=head_slow_order,
                )
            self.assertEqual(
                configs[-1].kwargs.get("head_slow_order", False), head_slow_order
            )
            runs.append((output, aux.lse, aux.max_scores))
        for ordered, unordered in zip(*runs, strict=True):
            self.assertTrue(torch.equal(ordered, unordered))
        output, lse, max_scores = runs[0]
        group = q_heads // kv_heads
        # One head at a time keeps the fp64 scores to a few GiB.
        for b, h in itertools.product(range(batch), range(q_heads)):
            rows = (slice(b, b + 1), slice(h, h + 1))
            kv_rows = (slice(b, b + 1), slice(h // group, h // group + 1))
            self._assert_matches_fp64(
                query[rows],
                key[kv_rows],
                value[kv_rows],
                output[rows],
                SimpleNamespace(lse=lse[rows], max_scores=max_scores[rows]),
                False,
            )

    @parametrize(
        "case",
        [
            subtest(
                (2, 16, 4, 512, 2048, True, torch.float16), name="causal_gqa_cross_fp16"
            ),
            subtest(
                (1, 8, 8, 1000, 1000, False, torch.float16), name="dense_ragged_fp16"
            ),
        ],
    )
    def test_gfx950_dualwave_against_triton(self, device, case):
        self._check_dualwave_against_triton(device, case)

    @parametrize(
        *_paired(
            (
                "head_dims",
                [
                    subtest(
                        dims,
                        name=f"qk{dims[0]}_v{dims[1]}"
                        if dims[0] != dims[1]
                        else f"d{dims[0]}",
                    )
                    # 160 reads K/V in place at the padded Q and O widths.
                    for dims in ((64, 128), (192, 128), (256, 256), (160, 160))
                ],
            ),
            (
                "case",
                [
                    subtest((1, 8, 8, 1024, 1024, False, torch.bfloat16), name="dense"),
                    subtest(
                        (1, 8, 8, 1024, 1024, True, torch.float16), name="causal_fp16"
                    ),
                    subtest(
                        (2, 16, 4, 1000, 1000, True, torch.bfloat16),
                        name="causal_gqa_ragged",
                    ),
                ],
            ),
        )
    )
    def test_gfx950_dualwave_head_dims_against_triton(self, device, head_dims, case):
        with _forward_configs() as configs:
            self._check_dualwave_against_triton(device, case, head_dims)
        kwargs = configs[-1].kwargs
        if head_dims == (160, 160):
            self.assertEqual(kwargs["kv_head_dims"], head_dims)
        else:
            self.assertEqual(kwargs["v_head_dim"], head_dims[1])
        if _dualwave_wide(head_dims):
            self.assertEqual(kwargs["num_waves"], 4)

    @parametrize("case", list(_DUALWAVE_MOD_CASES))
    def test_gfx950_dualwave_mods_against_triton(self, device, case):
        self._require_runtime()
        query, key, value, block_mask, reference_mask, score_mod = _dualwave_mod_inputs(
            case, device
        )
        _, output, aux, code, selected = self._run_flydsl_forward(
            query,
            key,
            value,
            block_mask,
            force_dualwave=True,
            score_mod=score_mod,
            dualwave_causal=False,
        )
        self.assertIn(_DUALWAVE_FORWARD, code)
        self.assertNotIn(_FUSED_FORWARD, code)
        self.assertEqual(selected, [[selected[0][0]]])
        self.assertIn("dualwave", selected[0][0])
        self._assert_matches_triton(
            query,
            key,
            value,
            output,
            aux,
            block_mask=reference_mask,
            score_mod=score_mod,
            enable_gqa=True,
        )

    @parametrize("case", ["dense", "causal", "key_only"])
    def test_gfx950_dualwave_broadcast_kv_batch(self, device, case):
        self._require_runtime()
        batch, seq = 3, 1024
        query, key, value, _ = self._dualwave_inputs(
            device, batch=batch, q_heads=16, kv_heads=4, seq=seq, causal=False
        )
        causal = case == "causal"
        block_mask = None
        if case == "key_only":
            # V keeps a batch per query batch, so only K is read from batch 0.
            key = key[:1].expand(batch, -1, -1, -1)
        elif causal:
            key, value = key[:1], value[:1]
            block_mask = create_block_mask(
                lambda b, h, q, kv: q >= kv, batch, None, seq, seq, device=device
            )
        else:
            # Without a BlockMask the K/V batch must match; expand it in place.
            key, value = (t[:1].expand(batch, -1, -1, -1) for t in (key, value))
        with _forward_configs() as configs:
            _, output, aux, code, _ = self._run_flydsl_forward(
                query, key, value, block_mask, force_dualwave=True
            )
        self.assertIn(_DUALWAVE_FORWARD, code)
        self.assertEqual(configs[-1].kwargs["k_stride"][0], 0)
        self._assert_matches_fp64(query, key, value, output, aux, causal)

    @parametrize(
        "q_heads,kv_heads,causal,head_dims",
        [
            subtest((16, 4, True, (128, 128)), name="causal_gqa_flydsl_bwd"),
            subtest((8, 8, False, (96, 96)), name="dense_mha_flydsl_bwd_d96"),
        ],
    )
    def test_gfx950_dualwave_lse_feeds_backward(
        self, device, q_heads, kv_heads, causal, head_dims
    ):
        self._require_runtime()
        seq = 640
        query, key, value, block_mask = self._dualwave_inputs(
            device,
            batch=1,
            q_heads=q_heads,
            kv_heads=kv_heads,
            seq=seq,
            causal=causal,
            head_dims=head_dims,
        )
        torch.manual_seed(24)
        grad_output = torch.randn(
            *query.shape[:-1], value.size(-1), device=device, dtype=query.dtype
        )
        inputs, output, _, code, _ = self._run_flydsl_forward(
            query, key, value, block_mask, force_dualwave=True, requires_grad=True
        )
        self.assertIn(_DUALWAVE_FORWARD, code)
        _, backward_code = run_and_get_code(lambda: output.backward(grad_output))
        backward_code = "\n".join(backward_code)
        self.assertIn("flydsl_fused_flex_attention_backward_", backward_code)
        grads = [t.grad for t in inputs]

        reference_inputs = tuple(
            t.detach().clone().requires_grad_() for t in (query, key, value)
        )
        torch._dynamo.reset()
        reference = torch.compile(
            lambda q, k, v: flex_attention(
                q,
                k,
                v,
                block_mask=block_mask,
                enable_gqa=q_heads != kv_heads,
                kernel_options={"BACKEND": "TRITON"},
            ),
            fullgraph=True,
        )(*reference_inputs)
        reference.backward(grad_output)
        golden_inputs = tuple(
            t.detach().double().requires_grad_() for t in (query, key, value)
        )
        golden = flex_attention(
            *golden_inputs, block_mask=block_mask, enable_gqa=q_heads != kv_heads
        )
        golden.backward(grad_output.double())
        self._assert_close_to_fp64(output, reference, golden, atol=0.03, rtol=0.02)
        # A natural-log LSE from the forward would skew every gradient by ~ln 2.
        for grad, reference_input, golden_input in zip(
            grads, reference_inputs, golden_inputs
        ):
            self._assert_close_to_fp64(
                grad, reference_input.grad, golden_input.grad, atol=0.04, rtol=0.03
            )

    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_dualwave_autotunes_against_upstream(self, device):
        self._require_runtime()
        query, key, value, block_mask = self._dualwave_inputs(
            device, batch=1, q_heads=16, kv_heads=16, seq=2048, causal=True
        )
        _, output, aux, code, selected = self._run_flydsl_forward(
            query, key, value, block_mask, force_dualwave=False
        )
        self.assertEqual(len(selected), 1)
        self.assertEqual(len(selected[0]), 2)
        self.assertTrue(any("dualwave" in name for name in selected[0]))
        self.assertTrue(_DUALWAVE_FORWARD in code or _FUSED_FORWARD in code)
        self._assert_matches_fp64(query, key, value, output, aux, True)

    @parametrize(
        *_paired(
            (
                "seq,kv_heads,causal,head_dims",
                [
                    subtest((1024, 8, False, (128, 128)), name="dense"),
                    subtest((1000, 2, False, (128, 128)), name="ragged_gqa"),
                    subtest((1024, 8, True, (128, 128)), name="causal"),
                    subtest((777, 4, False, (256, 256)), name="ragged_gqa_d256"),
                ],
            ),
            ("layout", ("bhsd", "bshd_gap", "bhsd_gap")),
        )
    )
    def test_gfx950_dualwave_strided_layouts(
        self, device, layout, seq, kv_heads, causal, head_dims
    ):
        # Each (b, h) slab is bounded on its own, so ragged rows read zeros and
        # drop their stores whichever batch or head follows in memory.
        self._require_runtime()
        query, key, value, block_mask = self._dualwave_inputs(
            device,
            batch=2,
            q_heads=8,
            kv_heads=kv_heads,
            seq=seq,
            causal=causal,
            head_dims=head_dims,
            layout=layout,
        )
        with _forward_configs() as configs:
            _, output, aux, code, _ = self._run_flydsl_forward(
                query, key, value, block_mask, force_dualwave=True
            )
        self.assertIn(_DUALWAVE_FORWARD, code)
        self.assertEqual(configs[-1].kwargs["causal"], causal)
        self._assert_matches_fp64(query, key, value, output, aux, causal)

    @parametrize(
        "head_dims,dualwave",
        [((128, 128), True), ((256, 256), True), ((192, 128), False)],
    )
    @torch._inductor.config.patch(
        {"fx_graph_cache": False, "flydsl_enable_autotuning": False}
    )
    def test_gfx950_dense_bshd_prefill_default(self, device, head_dims, dualwave):
        # Without autotuning, dense BSHD prefill with more Q blocks than CUs
        # runs only the dual-wave forward at the head dims it is faster at.
        self._require_runtime()
        num_cus = torch.cuda.get_device_properties(device).multi_processor_count
        heads = num_cus // 8 + 8
        query, key, value, _ = self._dualwave_inputs(
            device,
            batch=1,
            q_heads=heads,
            kv_heads=heads,
            seq=1024,
            causal=False,
            head_dims=head_dims,
        )
        selected = []
        select = flex_flydsl_attention.autotune_select_algorithm

        def spy_select(name, choices, *args, **kwargs):
            selected.append([choice.name for choice in choices])
            return select(name, choices, *args, **kwargs)

        def run(q, k, v):
            return flex_attention(
                q,
                k,
                v,
                kernel_options={"BACKEND": "FLYDSL"},
                return_aux=AuxRequest(lse=True, max_scores=True),
            )

        torch._dynamo.reset()
        with mock.patch.object(
            flex_flydsl_attention, "autotune_select_algorithm", spy_select
        ):
            output, aux = torch.compile(run, fullgraph=True)(query, key, value)
        self.assertEqual(len(selected), 1)
        self.assertEqual(len(selected[0]), 1)
        self.assertEqual("dualwave" in selected[0][0], dualwave)
        self._assert_matches_fp64(query, key, value, output, aux, False)

    @parametrize("head_dims,dualwave", [((256, 256), True), ((128, 128), False)])
    @torch._inductor.config.patch(
        {"fx_graph_cache": False, "flydsl_enable_autotuning": False}
    )
    def test_gfx950_causal_default(self, device, head_dims, dualwave):
        # Without autotuning, a causal BlockMask runs only the dual-wave
        # forward, reading its block lists, at the head dims it is faster at.
        self._require_runtime()
        query, key, value, block_mask = self._dualwave_inputs(
            device,
            batch=2,
            q_heads=8,
            kv_heads=2,
            seq=1000,
            causal=True,
            head_dims=head_dims,
        )
        selected = []
        select = flex_flydsl_attention.autotune_select_algorithm

        def spy_select(name, choices, *args, **kwargs):
            selected.append([choice.name for choice in choices])
            return select(name, choices, *args, **kwargs)

        def run(q, k, v, block_mask):
            return flex_attention(
                q,
                k,
                v,
                block_mask=block_mask,
                enable_gqa=True,
                kernel_options={"BACKEND": "FLYDSL"},
                return_aux=AuxRequest(lse=True, max_scores=True),
            )

        torch._dynamo.reset()
        with (
            mock.patch.object(
                flex_flydsl_attention, "autotune_select_algorithm", spy_select
            ),
            _forward_configs() as configs,
        ):
            output, aux = torch.compile(run, fullgraph=True)(
                query, key, value, block_mask
            )
        self.assertEqual(len(selected), 1)
        self.assertEqual(len(selected[0]), 1)
        self.assertEqual("dualwave" in selected[0][0], dualwave)
        if dualwave:
            self.assertTrue(configs[-1].kwargs["block_lists"])
            self.assertFalse(configs[-1].kwargs["causal"])
        self._assert_matches_fp64(query, key, value, output, aux, True)

    @parametrize("mask_kind", ["dense", "causal", "empty_heads"])
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_backward_direct_dq(self, device, mask_kind):
        # One Q block and one KV owner: the compute kernel stores dQ itself,
        # and zeroes it for heads whose block list is empty.
        self._require_runtime()
        query, key, value = _make_qkv(
            device=device, q_heads=4, seq_q=100, seq_kv=128, qk_dim=64, v_dim=64
        )
        block_mask = None
        if mask_kind == "causal":
            block_mask = create_block_mask(
                lambda b, h, q, kv: q >= kv, 1, 1, 100, 128, device=device
            )
        elif mask_kind == "empty_heads":
            block_mask = create_block_mask(
                lambda b, h, q, kv: (h < 2) & (q >= kv), 1, 4, 100, 128, device=device
            )
        # Freed small-pool NaNs make an unwritten dQ row fail the comparison.
        poison = [torch.full((1 << 14,), math.nan, device=device) for _ in range(64)]
        del poison
        self._compare_backward(
            query, key, value, block_mask=block_mask, dq_accum_fp32=True
        )

    @parametrize("mask_kind", ["causal", "window"])
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_backward_dq_slots(self, device, mask_kind):
        # Few heads pick one slot per KV owner; the cap makes owners share slots.
        self._require_runtime()
        slots = 3
        seq = 2048
        query, key, value = _make_qkv(device=device, seq_q=seq, seed=29)
        mask_mods = {
            "causal": lambda b, h, q, kv: q >= kv,
            "window": lambda b, h, q, kv: (q >= kv) & (q - kv < (h + 1) * 300),
        }
        block_mask = None
        if mask_kind != "dense":
            block_mask = create_block_mask(
                mask_mods[mask_kind], 1, 2, seq, seq, device=device
            )
        plans, uncapped = [], []

        def recording_plan(*args, **kwargs):
            plans.append(backward_plan(*args, **kwargs))
            return plans[-1]

        def recording_choice(*args, **kwargs):
            uncapped.append(
                choose_dq_partitions(*args, **{**kwargs, "slot_limit": None})
            )
            return choose_dq_partitions(*args, **kwargs)

        backward_plan = flydsl_kernels.plan.backward_plan
        choose_dq_partitions = flydsl_kernels.bwd_utils.choose_dq_partitions
        with (
            mock.patch.object(flydsl_kernels.plan, "backward_plan", recording_plan),
            mock.patch.object(
                flydsl_kernels.bwd_utils, "choose_dq_partitions", recording_choice
            ),
        ):
            self._compare_backward(
                query,
                key,
                value,
                block_mask=block_mask,
                dq_accum_fp32=True,
                flydsl_options={"bwd_FLYDSL_DQ_SLOTS": slots},
            )
        # Inductor plans the backward, then the kernels plan it again.
        self.assertTrue(plans)
        self.assertEqual({plan["dq_partitions"] for plan in plans}, {slots})
        self.assertTrue(uncapped and min(uncapped) > slots, uncapped)

    @parametrize("layout", ("transposed", "kv_expanded", "grad_lse"))
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_split_backward_layouts(self, device, layout):
        self._require_runtime()
        query, key, value = _make_qkv(
            device=device,
            batch=1 if layout == "kv_expanded" else 2,
            q_heads=4,
            kv_heads=2,
            seq_q=640,
            seq_kv=640,
            seed=59,
            transposed=layout == "transposed",
        )
        if layout == "kv_expanded":
            query = query.expand(2, -1, -1, -1).contiguous()
        self._compare_backward(
            query,
            key,
            value,
            block_mask=None,
            dq_accum_fp32=True,
            grad_lse=layout == "grad_lse",
            expand_kv=layout == "kv_expanded",
            split=True,
        )

    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_split_backward_dynamic_shapes(self, device):
        self._require_runtime()
        torch._dynamo.reset()
        compiled = torch.compile(
            lambda q, k, v: flex_attention(
                q, k, v, enable_gqa=True, kernel_options={"BACKEND": "FLYDSL"}
            ),
            dynamic=True,
            fullgraph=True,
        )
        codes = []
        # 1001 query rows leave a partial 4-row group in the last Q block.
        for batch, seq_q, seq_kv in ((1, 384, 512), (2, 1001, 777)):
            query, key, value = (
                t.requires_grad_()
                for t in _make_qkv(
                    device=device,
                    batch=batch,
                    q_heads=4,
                    kv_heads=2,
                    seq_q=seq_q,
                    seq_kv=seq_kv,
                    seed=61,
                )
            )
            grad_output = torch.randn_like(query)
            # Under dynamic shapes the backward may compile with the forward.
            output, code = run_and_get_code(compiled, query, key, value)
            grads, backward_code = run_and_get_code(
                lambda: torch.autograd.grad(output, (query, key, value), grad_output)
            )
            codes += code + backward_code
            expected = _attention_grads_fp64(
                query, key, value, grad_output, lambda b, h, q, kv: q >= 0
            )
            for grad, expected_grad in zip(grads, expected):
                error = (grad.double() - expected_grad).norm() / expected_grad.norm()
                self.assertLess(error.item(), 0.005)
        codes = "\n".join(codes)
        self.assertIn("build_split_bwd_dq", codes)
        self.assertNotIn(_FUSED_BACKWARD, codes)

    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_split_backward_ignores_dq_workspace_limit(self, device):
        self._require_runtime()
        torch._dynamo.reset()
        query, key, value = (
            t.requires_grad_() for t in _make_qkv(device=device, seq_q=512, seed=71)
        )
        compiled = torch.compile(
            lambda q, k, v: flex_attention(
                q, k, v, kernel_options={"BACKEND": "FLYDSL"}
            ),
            fullgraph=True,
        )
        with mock.patch.object(flydsl_kernels.bwd_utils, "MAX_DQ_WORKSPACE_BYTES", 0):
            output, code = run_and_get_code(compiled, query, key, value)
            _, backward_code = run_and_get_code(lambda: output.sum().backward())
        self.assertIn("build_split_bwd_dq", "\n".join(code + backward_code))

    @parametrize(
        "case",
        ["score_mod", "causal_block_256", "document", "opted_out", "one_kv_block"],
    )
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_split_backward_falls_back_to_fused(self, device, case):
        self._require_runtime()
        if case == "one_kv_block":
            query, key, value = _make_qkv(
                device=device, batch=128, q_heads=8, seq_q=128, qk_dim=64, v_dim=64
            )
        else:
            query, key, value = _make_qkv(device=device, seed=67)
        block_mask = score_mod = None
        options = {}

        def causal(b, h, q, kv):
            return q >= kv

        def two_documents(b, h, q, kv):
            return (q >= kv) & ((q < 128) | (kv >= 128))

        if case == "score_mod":

            def score_mod(score, b, h, q, kv):
                return score * 0.5

        elif case in ("causal_block_256", "document"):
            # Only an explicit opt-in reaches the BlockMask checks.
            options["FLYDSL_SPLIT_BACKWARD"] = True
            block_mask = create_block_mask(
                two_documents if case == "document" else causal,
                1,
                1,
                256,
                256,
                device=device,
                BLOCK_SIZE=128 if case == "document" else 256,
            )
        elif case == "opted_out":
            options["FLYDSL_SPLIT_BACKWARD"] = False
        torch._dynamo.reset()
        query.requires_grad_()
        output, _ = run_and_get_code(
            torch.compile(
                lambda q, k, v: flex_attention(
                    q,
                    k,
                    v,
                    score_mod=score_mod,
                    block_mask=block_mask,
                    kernel_options={"BACKEND": "FLYDSL", **options},
                )
            ),
            query,
            key,
            value,
        )
        _, backward_code = run_and_get_code(lambda: output.sum().backward())
        backward_code = "\n".join(backward_code)
        self.assertIn(_FUSED_BACKWARD, backward_code)
        self.assertNotIn("build_split_bwd_dq", backward_code)

    @parametrize(
        *_paired(
            ("seq_q,seq_kv,q_heads,kv_heads,mask_kind,score_mod", _RAGGED_CASES),
            ("backward", _DIRECTIONS),
        )
    )
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_ragged(
        self, device, backward, seq_q, seq_kv, q_heads, kv_heads, mask_kind, score_mod
    ):
        self._require_runtime()
        query, key, value = _make_qkv(
            device=device,
            q_heads=q_heads,
            kv_heads=kv_heads,
            seq_q=seq_q,
            seq_kv=seq_kv,
            seed=46 if backward else 45,
        )
        mask_mod = _ragged_mask_mod(mask_kind, seq_q, seq_kv)
        block_mask = None
        if mask_kind != "dense":
            block_mask = create_block_mask(
                mask_mod, 1, 1, seq_q, seq_kv, device=device, BLOCK_SIZE=128
            )
        if backward:
            self._compare_backward(
                query,
                key,
                value,
                block_mask=block_mask,
                dq_accum_fp32=True,
                fp64_mask_mod=mask_mod if score_mod is None else None,
                score_mod=score_mod,
            )
            return
        _, aux = self._compare_forward(
            query,
            key,
            value,
            block_mask=block_mask,
            enable_gqa=q_heads != kv_heads,
            return_aux=True,
            score_mod=score_mod,
        )
        if mask_kind == "empty_rows":
            self.assertTrue(torch.isneginf(aux.lse[:, :, :200]).all())

    @parametrize(
        *_paired(
            ("block_size,seq_q,seq_kv,mask_kind", _BLOCK_SIZE_CASES),
            ("backward", _DIRECTIONS),
        )
    )
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_block_sizes(
        self, device, backward, block_size, seq_q, seq_kv, mask_kind
    ):
        self._require_runtime()
        query, key, value = _make_qkv(
            device=device,
            q_heads=4,
            kv_heads=2,
            seq_q=seq_q,
            seq_kv=seq_kv,
            seed=48 if backward else 47,
        )
        reference = {"reference_options": _triton_tile_options(block_size)}
        if mask_kind.startswith("block_sparse"):
            # Over a no-op mask_mod only the lists select keys.
            generator = torch.Generator().manual_seed(sum(block_size) + seq_q)
            metadata = _random_block_lists(
                generator, 1, 1, -(-seq_q // block_size[0]), -(-seq_kv // block_size[1])
            )
            mask_mod = (
                None
                if mask_kind == "block_sparse"
                else _ragged_mask_mod(mask_kind, seq_q, seq_kv)
            )

            def from_lists(lists):
                return BlockMask.from_kv_blocks(
                    *(t.to(device) for t in lists),
                    BLOCK_SIZE=block_size,
                    mask_mod=mask_mod,
                    seq_lengths=(seq_q, seq_kv),
                )

            block_mask = from_lists(metadata)
            reference["reference_block_mask"] = from_lists(
                _sorted_block_lists(metadata)
            )
        else:
            block_mask = create_block_mask(
                _ragged_mask_mod(mask_kind, seq_q, seq_kv),
                1,
                1,
                seq_q,
                seq_kv,
                device=device,
                BLOCK_SIZE=block_size,
            )
        if backward:
            self._compare_backward(
                query,
                key,
                value,
                block_mask=block_mask,
                dq_accum_fp32=True,
                fp64_mask_mod=(
                    None
                    if mask_kind.startswith("block_sparse")
                    else _ragged_mask_mod(mask_kind, seq_q, seq_kv)
                ),
                **reference,
            )
            return
        self._compare_forward(
            query,
            key,
            value,
            block_mask=block_mask,
            enable_gqa=True,
            return_aux=True,
            **reference,
        )

    @parametrize("split", (False, True))
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_lse_aux_backward(self, device, split):
        self._require_runtime()
        query, key, value = _make_qkv(device=device, seed=44)
        block_mask = create_block_mask(
            lambda batch, head, query_index, key_index: query_index >= key_index,
            1,
            1,
            256,
            256,
            device=device,
            BLOCK_SIZE=128,
        )
        self._compare_backward(
            query,
            key,
            value,
            block_mask=block_mask,
            dq_accum_fp32=True,
            grad_lse=True,
            split=split,
        )

    @parametrize("qk_dim", (128, 192))
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_strided_sliding_window_backward(self, device, qk_dim):
        self._require_runtime()
        query, key, value = _make_qkv(
            device=device,
            batch=2,
            q_heads=4,
            seq_q=512,
            qk_dim=qk_dim,
            seed=45,
            transposed=True,
        )
        for tensor in (query, key, value):
            self.assertFalse(tensor.is_contiguous())
        block_mask = create_block_mask(
            lambda batch, head, query_index, key_index: (
                (query_index >= key_index) & (query_index - key_index < 256)
            ),
            2,
            1,
            512,
            512,
            device=device,
            BLOCK_SIZE=128,
        )
        self._compare_backward(
            query, key, value, block_mask=block_mask, dq_accum_fp32=True
        )

    @parametrize(
        "window_device,window_dtype",
        [
            subtest(("cpu", torch.int64), name="cpu_int64"),
            subtest(("cuda", torch.int32), name="device_int32"),
        ],
    )
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_scalar_tensor_capture(self, device, window_device, window_dtype):
        self._require_runtime()

        def sliding_window_mask(window):
            def sliding_window(b, h, q_idx, kv_idx):
                return (q_idx >= kv_idx) & (q_idx - kv_idx < window)

            return create_block_mask(
                sliding_window, 1, 1, 512, 512, device=device, BLOCK_SIZE=128
            )

        window = torch.tensor(96, device=window_device, dtype=window_dtype)
        query, key, value = _make_qkv(device=device, seq_q=512, seed=46)
        block_mask = sliding_window_mask(window)
        # Triton cannot load a CPU capture, so its reference reads a device copy.
        reference = {"reference_block_mask": sliding_window_mask(window.to(device))}
        self._compare_forward(query, key, value, block_mask=block_mask, **reference)
        self._compare_backward(
            query, key, value, block_mask=block_mask, dq_accum_fp32=True, **reference
        )

    @parametrize(
        "name",
        ["nested_offsets_int64", "float_threshold"],
    )
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_mask_mod_parity(self, device, name):
        self._require_runtime()
        seq = 512
        positions = torch.arange(seq, device=device)
        documents = (positions // 160).to(torch.int64) * (1 << 33) - (1 << 34)
        offsets = torch.tensor([0], device=device)
        slopes = torch.tensor([0.05, 0.4], device=device, dtype=torch.bfloat16)
        mask_mods = {
            "document_int64": lambda b, h, q, kv: documents[q] == documents[kv],
            "nested_offsets_int64": lambda b, h, q, kv: documents[offsets[b] + q]
            == documents[kv],
            "float_threshold": lambda b, h, q, kv: (q - kv).abs() * slopes[h] < 6.0,
            "strided_modulo": lambda b, h, q, kv: (q >= kv)
            & (((q - kv) % 64 < 16) | (kv // 128 == q // 128)),
        }
        query, key, value = _make_qkv(device=device, seq_q=seq, seed=61)
        block_mask = create_block_mask(
            mask_mods[name], 1, 1, seq, seq, device=device, BLOCK_SIZE=128
        )
        self._compare_forward(query, key, value, block_mask=block_mask, return_aux=True)
        self._compare_backward(
            query, key, value, block_mask=block_mask, dq_accum_fp32=True
        )

    @parametrize("split_kv", [False, True])
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_nan_score_rows_store_nan_lse(self, device, split_kv):
        self._require_runtime()

        def nan_score(score, b, h, q_idx, kv_idx):
            return torch.where((q_idx == 0) & (kv_idx == 5), float("nan"), score)

        query, key, value = _make_qkv(
            device=device, seq_q=1 if split_kv else 256, seq_kv=8192
        )
        with _forward_configs() as configs:
            _, aux = torch.compile(
                lambda q, k, v: flex_attention(
                    q,
                    k,
                    v,
                    score_mod=nan_score,
                    kernel_options={"BACKEND": "FLYDSL", "FLYDSL_SPLIT_KV": split_kv},
                    return_aux=AuxRequest(lse=True),
                ),
                fullgraph=True,
            )(query, key, value)
        self.assertEqual(configs[-1].kv_splits > 1, split_kv)
        self.assertTrue(torch.isnan(aux.lse[:, :, 0]).all())
        self.assertTrue(torch.isfinite(aux.lse[:, :, 1:]).all())

    @parametrize("case", ["prefill", "decode_split"])
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_large_negative_scores_match_triton(self, device, case):
        """Rows whose every score is -1e30 average V, as in Triton."""
        self._require_runtime()

        def odd_rows_low(score, b, h, q_idx, kv_idx):
            return torch.where(q_idx % 2 == 0, score, -1e30)

        seq_q, seq_kv = {
            "prefill": (256, 512),
            "decode_split": (4, 4096),
        }[case]
        query, key, value = _make_qkv(device=device, seq_q=seq_q, seq_kv=seq_kv)
        self._compare_forward(
            query,
            key,
            value,
            score_mod=odd_rows_low,
            flydsl_options={"FLYDSL_SPLIT_KV": True}
            if case == "decode_split"
            else None,
        )
        if case != "prefill":
            return
        # An fp32 LSE of -1e30 drops log(Sk), so these rows' dV is Sk times
        # fp64's in Triton too: match Triton rather than fp64.
        grad_output = torch.randn_like(query)
        counters.clear()
        grads = {}
        for backend in ("TRITON", "FLYDSL"):
            inputs = [t.detach().clone().requires_grad_() for t in (query, key, value)]
            output = torch.compile(
                lambda q, k, v: flex_attention(
                    q,
                    k,
                    v,
                    score_mod=odd_rows_low,
                    kernel_options={"BACKEND": backend},
                ),
                fullgraph=True,
            )(*inputs)
            output.backward(grad_output)
            grads[backend] = [t.grad for t in inputs]
        self.assertEqual(counters["inductor"]["flydsl_flex_bwd_fallback"], 0)
        for grad, reference in zip(grads["FLYDSL"], grads["TRITON"], strict=True):
            self.assertEqual(grad, reference, atol=2e-2, rtol=2e-2)

    @parametrize(
        "case",
        ["scalar", "indexed", "remainder_by_capture"],
    )
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_score_mod_captured_tensor_arithmetic(self, device, case):
        self._require_runtime()
        temperature = torch.tensor(2.0, device=device)
        slopes = torch.tensor([0.1, 0.4], device=device)
        offset = torch.tensor(13.0, device=device)

        def score_mod(score, b, h, q_idx, kv_idx):
            if case == "scalar":
                return score / (temperature + 1)
            if case == "remainder_by_capture":
                return score + 0.05 * ((kv_idx + 13.0) % (offset + 48))
            return score - (slopes * 0.5)[h] * (q_idx - kv_idx).abs()

        query, key, value = _make_qkv(device=device)
        self._compare_forward(query, key, value, score_mod=score_mod)
        self._compare_backward(
            query, key, value, block_mask=None, dq_accum_fp32=False, score_mod=score_mod
        )

    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_backward_score_mod_repeats_exactly(self, device):
        # A packed f32 op_sel that gfx950 mishandles drops the score_mod term from
        # some probabilities, and only in some runs.
        self._require_runtime()

        def score_mod(score, b, h, q_idx, kv_idx):
            return score + 0.05 * ((kv_idx + 13.0) % 61)

        def attention(q, k, v):
            return flex_attention(
                q, k, v, score_mod=score_mod, kernel_options={"BACKEND": "FLYDSL"}
            )

        compiled = torch.compile(attention, fullgraph=True)
        torch.manual_seed(0)
        inputs = [
            torch.randn(1, 2, 256, 128, device=device, dtype=torch.bfloat16)
            for _ in range(3)
        ]
        grad_output = torch.randn_like(inputs[0])
        references = [t.double().requires_grad_() for t in inputs]
        flex_attention(*references, score_mod=score_mod).backward(grad_output.double())
        counters.clear()
        first = None
        for _ in range(8):
            leaves = [t.detach().requires_grad_() for t in inputs]
            compiled(*leaves).backward(grad_output)
            for leaf, reference in zip(leaves, references, strict=True):
                self.assertEqual(
                    leaf.grad.double(), reference.grad, atol=2e-2, rtol=2e-2
                )
            if first is None:
                first = [leaf.grad for leaf in leaves[1:]]
            for leaf, grad in zip(leaves[1:], first, strict=True):
                self.assertEqual(leaf.grad, grad, atol=0, rtol=0)
        self.assertEqual(counters["inductor"]["flydsl_flex_bwd_fallback"], 0)

    @parametrize("case", ["remainder", "float_scale"])
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_mask_mod_captured_tensor_arithmetic(self, device, case):
        self._require_runtime()
        lengths = torch.tensor([200, 100], device=device, dtype=torch.int32)
        offsets = torch.tensor([[3, 9], [1, 7]], device=device)
        scale = torch.tensor(0.5, device=device)

        def mask_mod(b, h, q_idx, kv_idx):
            if case == "remainder":
                return kv_idx + (offsets % 5)[b, h] <= q_idx + 64
            return kv_idx < (lengths.float() * scale)[b]

        query, key, value = _make_qkv(device=device, batch=2)
        block_mask = create_block_mask(mask_mod, 2, 2, 256, 256, device=device)
        self._compare_forward(query, key, value, block_mask=block_mask)
        self._compare_backward(
            query, key, value, block_mask=block_mask, dq_accum_fp32=False
        )

    def test_gfx950_mask_mod_broadcast_captures_raise(self, device):
        self._require_runtime()
        lengths = torch.tensor([200, 100], device=device, dtype=torch.int32)
        offsets = torch.tensor([[3, 9], [1, 7]], device=device)

        def mask_mod(b, h, q_idx, kv_idx):
            return kv_idx < (lengths[:, None] + offsets)[b, h] + 50

        query, key, value = _make_qkv(device=device, batch=2)
        block_mask = create_block_mask(mask_mod, 2, 2, 256, 256, device=device)
        with self.assertRaisesRegex(Exception, "broadcasting captured buffers"):
            torch.compile(
                lambda q, k, v: flex_attention(
                    q, k, v, block_mask=block_mask, kernel_options={"BACKEND": "FLYDSL"}
                ),
                fullgraph=True,
            )(query, key, value)

    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_sliced_block_mask_decode(self, device):
        """A decode row sliced from a prefill mask has strided block lists."""
        self._require_runtime()
        position = 1000

        def mask_mod(b, h, q_idx, kv_idx):
            return q_idx + position >= kv_idx

        block_mask = create_block_mask(
            lambda b, h, q_idx, kv_idx: q_idx >= kv_idx, 2, 4, 2048, 2048, device=device
        )[:, :, position // 128]
        self.assertFalse(block_mask.kv_num_blocks.is_contiguous())
        block_mask.mask_mod = mask_mod
        block_mask.seq_lengths = (1, 2048)
        query, key, value = _make_qkv(
            device=device, batch=2, q_heads=4, seq_q=1, seq_kv=2048, qk_dim=64, v_dim=64
        )
        self._compare_forward(query, key, value, block_mask=block_mask)
        self._compare_backward(
            query, key, value, block_mask=block_mask, dq_accum_fp32=False
        )

    @parametrize("mod", ["mask", "score"])
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_closure_int_recompiles_like_triton(self, device, mod):
        """A Python int a mod closes over becomes a runtime scalar, as in Triton,
        instead of a constant recompiled for every value; gradients flow through
        a score_mod that also reads a captured tensor."""
        self._require_runtime()
        query, key, value = _make_qkv(
            device=device, q_heads=4, seq_q=1, seq_kv=4096, qk_dim=64, v_dim=64
        )
        bias = torch.linspace(-0.5, 0.5, 4, device=device)
        grad_output = torch.randn_like(query)

        def mods(position):
            def mask_mod(b, h, q_idx, kv_idx):
                return q_idx + position >= kv_idx

            def score_mod(score, b, h, q_idx, kv_idx):
                return score + bias[h] - 0.01 * (q_idx + position - kv_idx).abs()

            if mod == "score":
                return {"score_mod": score_mod}
            return {
                "block_mask": create_block_mask(mask_mod, 1, 1, 1, 4096, device=device)
            }

        from torch._inductor.kernel.flex import flex_attention as lowering

        lower_backward = lowering.create_flydsl_flex_attention_backward_kernel
        # (captured gradients, captures) per backward lowering, which runs on
        # the autograd thread.
        grad_counts = []

        def checked_backward(*args, **kwargs):
            result = lower_backward(*args, **kwargs)
            grad_counts.append((len(result[3]), len(kwargs["score_mod_other_buffers"])))
            return result

        self.enterContext(
            mock.patch.object(
                lowering,
                "create_flydsl_flex_attention_backward_kernel",
                checked_backward,
            )
        )
        frame_counts = {}
        for backend in ("TRITON", "FLYDSL"):
            torch._dynamo.reset()
            counters.clear()
            counter = CompileCounterWithBackend("inductor")

            def attention(q, k, v, position, block_mask=None):
                kwargs = {"block_mask": block_mask}
                if mod == "score":
                    kwargs = mods(position)
                return flex_attention(
                    q, k, v, kernel_options={"BACKEND": backend}, **kwargs
                )

            compiled = torch.compile(attention, backend=counter, fullgraph=True)
            for position in range(1000, 1006):
                inputs = [
                    t.detach().clone().requires_grad_() for t in (query, key, value)
                ]
                references = [t.detach().double().requires_grad_() for t in inputs]
                block_mask = mods(position).get("block_mask")
                output = compiled(*inputs, position, block_mask)
                output.backward(grad_output)
                reference = flex_attention(*references, **mods(position))
                reference.backward(grad_output.double())
                self.assertEqual(output.double(), reference, atol=2e-2, rtol=2e-2)
                for tensor, expected in zip(inputs, references, strict=True):
                    self.assertEqual(
                        tensor.grad.double(), expected.grad, atol=2e-2, rtol=2e-2
                    )
            if backend == "FLYDSL":
                self.assertEqual(counters["inductor"]["flydsl_flex_bwd_fallback"], 0)
            frame_counts[backend] = counter.frame_count
        self.assertEqual(frame_counts["FLYDSL"], frame_counts["TRITON"])
        self.assertTrue(grad_counts)
        for grads, captures in grad_counts:
            self.assertEqual(grads, captures)

    @parametrize(
        "mod,expr,values",
        [
            ("mask", "plus_one", (17, -40, 130)),
            ("mask", "bitwise", (-40, 3, 130)),
            # Past 2**24, where fp32 no longer holds every integer.
            ("score", "plus_one", (99_999_990, 100_000_050)),
            # Python's % and abs, not FlyDSL's.
            ("score", "mod", (-40, -39, 12)),
            ("score", "abs", (-40, 3, 130)),
            ("score", "index", (-40, 3, 130)),
        ],
    )
    @torch._inductor.config.patch({"fx_graph_cache": False})
    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_gfx950_data_dependent_closure_int(self, device, mod, expr, values):
        """Mods read an int from ``.item()`` as an int64 runtime scalar, as
        CuteDSL passes aux_scalars, and compute expressions of it in the kernel."""
        self._require_runtime()
        query, key, value = _make_qkv(
            device=device, q_heads=4, seq_q=256, seq_kv=256, qk_dim=64, v_dim=64
        )
        grad_output = torch.randn_like(query)
        bias = torch.linspace(-1, 1, 16, device=device)

        def derive(position):
            return {
                "mod": lambda: position % 7,
                # abs of a computed value, which FlyDSL holds signless.
                "abs": lambda: abs(position % 7 - 10),
                "bitwise": lambda: (position & 12) ^ 5,
            }.get(expr, lambda: position + 1)()

        def mods(position):
            def score_mod(score, b, h, q_idx, kv_idx):
                # Varies along each row, so softmax cannot cancel a wrong value.
                score = score + 0.05 * ((kv_idx + position) % 61)
                if expr == "index":
                    score = score + bias[(q_idx + position) % 16]
                return score

            def mask_mod(b, h, q_idx, kv_idx):
                return kv_idx <= q_idx + position

            if mod == "mask":
                return {
                    "block_mask": create_block_mask(
                        mask_mod, None, None, 256, 256, device=query.device
                    )
                }
            return {"score_mod": score_mod}

        def attention(q, k, v, position):
            return flex_attention(
                q,
                k,
                v,
                kernel_options={"BACKEND": "FLYDSL"},
                **mods(derive(position.item())),
            )

        torch._dynamo.reset()
        counters.clear()
        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(attention, backend=counter, fullgraph=True)
        for position in values:
            inputs = [t.detach().clone().requires_grad_() for t in (query, key, value)]
            references = [t.detach().double().requires_grad_() for t in inputs]
            output = compiled(*inputs, torch.tensor(position, device=device))
            output.backward(grad_output)
            reference = flex_attention(*references, **mods(derive(position)))
            reference.backward(grad_output.double())
            self.assertEqual(output.double(), reference, atol=2e-2, rtol=2e-2)
            for tensor, expected in zip(inputs, references, strict=True):
                self.assertEqual(
                    tensor.grad.double(), expected.grad, atol=2e-2, rtol=2e-2
                )
        self.assertEqual(counter.frame_count, 1)
        self.assertEqual(counters["inductor"]["flydsl_flex_bwd_fallback"], 0)

    @parametrize("op", ["truncdiv", "isnan", "isinf"])
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_score_mod_ops(self, device, op):
        self._require_runtime()

        def score_mod(score, b, h, q_idx, kv_idx):
            if op == "truncdiv":
                return score + 0.01 * torch.div(
                    q_idx - kv_idx, 7, rounding_mode="trunc"
                )
            if op == "isnan":
                nan_below = (q_idx - kv_idx).float().sqrt()
                return torch.where(torch.isnan(nan_below), score - 1.0, score)
            infinite_on_diagonal = 1.0 / (q_idx - kv_idx).float()
            return torch.where(torch.isinf(infinite_on_diagonal), score + 2.0, score)

        query, key, value = _make_qkv(device=device)
        self._compare_forward(query, key, value, score_mod=score_mod)

    @parametrize("case", ["sparse", "empty_batch"])
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_backward_respects_block_mask_metadata(self, device, case):
        self._require_runtime()
        query, key, value = _make_qkv(
            device=device, batch=2 if case == "empty_batch" else 1, seed=25
        )
        kv_num_blocks = torch.tensor([[[0, 1]]], device=device, dtype=torch.int32)
        kv_indices = torch.tensor([[[[0], [1]]]], device=device, dtype=torch.int32)
        full_kv_num_blocks = torch.zeros_like(kv_num_blocks)
        full_kv_indices = torch.zeros_like(kv_indices)

        def causal(b, h, q, kv):
            return q >= kv

        block_mask = BlockMask.from_kv_blocks(
            kv_num_blocks,
            kv_indices,
            full_kv_num_blocks,
            full_kv_indices,
            BLOCK_SIZE=128,
            mask_mod=causal,
            seq_lengths=(256, 256),
            compute_q_blocks=True,
        )
        if case == "empty_batch":
            # One block spanning Sq and Sk, like the no-mask default, but
            # batch 1 attends nothing.
            block_mask = BlockMask.from_kv_blocks(
                torch.tensor([[[1]], [[0]]], device=device, dtype=torch.int32),
                torch.zeros(2, 1, 1, 1, device=device, dtype=torch.int32),
                BLOCK_SIZE=_LARGE_SPARSE_BLOCK_SIZE,
                mask_mod=noop_mask,
                seq_lengths=(1, 1),
            )
        self._compare_backward(
            query,
            key,
            value,
            block_mask=block_mask,
            dq_accum_fp32=True,
            split=None,
        )

    # Query head h reads BlockMask row h % H_mask, as in Triton; the rows differ
    # by head, so reading row h // G instead fails.  Prefill kernels read the
    # Hkv rows directly.
    @parametrize("mask_heads", [1, 2, 4])
    @parametrize("seq_q", [5, 384])
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_gqa_block_mask_heads(self, device, seq_q, mask_heads):
        self._require_runtime()
        query, key, value = _make_qkv(
            device=device, q_heads=4, kv_heads=2, seq_q=seq_q, seq_kv=1024, seed=13
        )
        block_mask = create_block_mask(
            lambda b, h, q_idx, kv_idx: (kv_idx // 128 + h) % 2 == 0,
            1,
            mask_heads,
            seq_q,
            1024,
            device=device,
        )
        self._compare_forward(
            query,
            key,
            value,
            block_mask=block_mask,
            enable_gqa=True,
            return_aux=True,
        )
        if seq_q >= 128 and mask_heads == 2:
            self._compare_backward(
                query, key, value, block_mask=block_mask, dq_accum_fp32=True
            )

    # Smaller blocks merge into 128x128 lists plus per-block states, whose rows
    # query head h also reads as h % Hkv.
    @parametrize(
        "block_size",
        [
            subtest(32, name="32"),
            subtest(64, name="64"),
            subtest((64, 128), name="64x128"),
        ],
    )
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_gqa_block_mask_heads_small_blocks(self, device, block_size):
        self._require_runtime()
        query, key, value = _make_qkv(
            device=device, q_heads=4, kv_heads=2, seq_q=512, seq_kv=512, seed=17
        )
        # The two rows leave different blocks empty, partial and full.
        block_mask = create_block_mask(
            lambda b, h, q_idx, kv_idx: torch.where(
                h % 2 == 0, q_idx >= kv_idx, kv_idx < 192
            ),
            1,
            2,
            512,
            512,
            device=device,
            BLOCK_SIZE=block_size,
        )
        self._compare_forward(
            query, key, value, block_mask=block_mask, enable_gqa=True, return_aux=True
        )
        self._compare_backward(
            query, key, value, block_mask=block_mask, dq_accum_fp32=True
        )

    @parametrize("seq_q", [1, 16])
    def test_gfx950_public_api_per_kv_head_decode(self, device, seq_q):
        self._require_runtime()
        batch, q_heads, kv_heads = 1, 64, 4
        seq_kv, head_dim = 8192, 128
        query, key, value = _make_qkv(
            device=device,
            batch=batch,
            q_heads=q_heads,
            kv_heads=kv_heads,
            seq_q=seq_q,
            seq_kv=seq_kv,
            qk_dim=head_dim,
            seed=9,
        )
        kv_num_blocks = torch.ones(
            1,
            kv_heads,
            1,
            device=device,
            dtype=torch.int32,
        )
        kv_indices = torch.zeros(
            1,
            kv_heads,
            1,
            16,
            device=device,
            dtype=torch.int32,
        )
        kv_indices[..., 0] = 63
        full_kv_num_blocks = torch.full(
            (1, kv_heads, 1),
            15,
            device=device,
            dtype=torch.int32,
        )
        full_kv_indices = torch.arange(
            15,
            device=device,
            dtype=torch.int32,
        ).view(1, 1, 1, 15) + (
            torch.arange(kv_heads, device=device, dtype=torch.int32).view(
                1, kv_heads, 1, 1
            )
            * 8
        )

        q_offset = seq_kv - seq_q

        def bottom_right_causal(b, h, q_idx, kv_idx):
            del b, h
            return q_idx + q_offset >= kv_idx

        block_mask = BlockMask.from_kv_blocks(
            kv_num_blocks,
            kv_indices,
            full_kv_num_blocks,
            full_kv_indices,
            BLOCK_SIZE=128,
            mask_mod=bottom_right_causal,
            seq_lengths=(seq_q, seq_kv),
            compute_q_blocks=False,
        )
        # Query head h reads BlockMask row h % Hkv, as in Triton.
        self._compare_forward(
            query,
            key,
            value,
            block_mask=block_mask,
            scale=head_dim**-0.5,
            enable_gqa=True,
            return_aux=True,
        )

    @parametrize(*_paired(("seq_q", [1, 300]), ("head_dim", [32, 80])))
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_padded_head_dim_ignores_row_gaps(self, device, seq_q, head_dim):
        # Q, K and V slice a fused projection whose unused columns hold NaNs;
        # the forward reads all three at their stored widths.
        self._require_runtime()
        batch, q_heads, kv_heads, seq_kv = 2, 8, 2, 384
        widths = (q_heads * head_dim, kv_heads * head_dim, kv_heads * head_dim)
        fused = torch.full(
            (batch, seq_kv, sum(widths) + 16),
            float("nan"),
            device=device,
            dtype=torch.bfloat16,
        )
        torch.manual_seed(25)
        fused[..., : sum(widths)] = torch.randn(
            batch, seq_kv, sum(widths), device=device, dtype=torch.bfloat16
        )
        query, key, value = (
            part.unflatten(-1, (-1, head_dim)).transpose(1, 2)
            for part in fused[..., : sum(widths)].split(widths, dim=-1)
        )
        self._compare_forward(
            query[:, :, :seq_q],
            key,
            value,
            block_mask=_bottom_right_mask(seq_q, seq_kv, device),
            enable_gqa=True,
            return_aux=True,
        )

    @parametrize(
        *_paired(
            (
                "head_dims",
                [
                    subtest((128, 256), name="qk128_v256"),
                    subtest((80, 80), name="d80"),
                    subtest((160, 160), name="d160", decorators=_SLOW),
                ],
            ),
            (
                "shape,mask_kind,score_mod,grad_lse",
                _head_dim_cases("causal", "gqa", "dlse", "document"),
            ),
        )
    )
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_head_dim_forward_backward(
        self, device, head_dims, shape, mask_kind, score_mod, grad_lse
    ):
        self._require_runtime()
        qk_dim, v_dim = head_dims
        query, key, value = _make_qkv(
            device=device,
            **{"seq_q": 512, "qk_dim": qk_dim, "v_dim": v_dim, **shape},
            seed=71,
        )
        seq_q, seq_kv = query.size(2), key.size(2)
        mask_mod, block_mask = _head_dim_case_mask(mask_kind, seq_q, seq_kv, device)
        self._compare_forward(
            query,
            key,
            value,
            block_mask=block_mask,
            enable_gqa=query.size(1) != key.size(1),
            return_aux=True,
            score_mod=score_mod,
        )
        self._compare_backward(
            query,
            key,
            value,
            block_mask=block_mask,
            dq_accum_fp32=True,
            fp64_mask_mod=None if score_mod or grad_lse else mask_mod,
            score_mod=score_mod,
            grad_lse=grad_lse,
        )

    def _run_single_pass_and_sliced(self, query, key, value, **kwargs):
        """The FlyDSL forward with and without ``FLYDSL_WIDE_SINGLE_PASS``."""
        results = []
        for single_pass in (True, False):
            torch._dynamo.reset()
            with _forward_configs() as configs:
                output, aux = torch.compile(
                    lambda q, k, v: flex_attention(
                        q,
                        k,
                        v,
                        enable_gqa=q.size(1) != k.size(1),
                        kernel_options={
                            "BACKEND": "FLYDSL",
                            "FLYDSL_WIDE_SINGLE_PASS": single_pass,
                        },
                        return_aux=AuxRequest(lse=True, max_scores=True),
                        **kwargs,
                    ),
                    fullgraph=True,
                )(query, key, value)
            self.assertEqual(configs[-1].kwargs.get("single_pass", False), single_pass)
            self.assertEqual(configs[-1].value_slices > 1, not single_pass)
            results.append((output, aux.lse, aux.max_scores))
        torch.cuda.synchronize()
        for single, sliced in zip(*results, strict=True):
            self.assertEqual(single, sliced, atol=2e-2, rtol=2e-2)

    @parametrize(
        *_paired(
            (
                "head_dims",
                [
                    subtest((384, 384), name="d384"),
                    subtest((512, 256), name="qk512_v256", decorators=_SLOW),
                ],
            ),
            (
                "shape,mask_kind,score_mod,grad_lse",
                _head_dim_cases("gqa", "ragged"),
            ),
        )
    )
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_single_pass_forward(
        self, device, head_dims, shape, mask_kind, score_mod, grad_lse
    ):
        self._require_runtime()
        qk_dim, v_dim = head_dims
        query, key, value = _make_qkv(
            device=device,
            **{"seq_q": 512, "qk_dim": qk_dim, "v_dim": v_dim, **shape},
            seed=73,
        )
        seq_q, seq_kv = query.size(2), key.size(2)
        mask_mod, block_mask = _head_dim_case_mask(mask_kind, seq_q, seq_kv, device)
        self._compare_forward(
            query,
            key,
            value,
            block_mask=block_mask,
            enable_gqa=query.size(1) != key.size(1),
            return_aux=True,
            score_mod=score_mod,
            flydsl_options={"FLYDSL_WIDE_SINGLE_PASS": True},
        )
        self._run_single_pass_and_sliced(
            query, key, value, block_mask=block_mask, score_mod=score_mod
        )

    @parametrize(
        *_paired(
            (
                "head_dims",
                [
                    subtest((512, 256), name="qk512_v256"),
                    subtest((128, 384), name="qk128_v384", decorators=_SLOW),
                ],
            ),
            (
                "shape,mask_kind,score_mod,grad_lse",
                _head_dim_cases("alibi", "document"),
            ),
        )
    )
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_single_pass_backward(
        self, device, head_dims, shape, mask_kind, score_mod, grad_lse
    ):
        self._require_runtime()
        qk_dim, v_dim = head_dims
        query, key, value = _make_qkv(
            device=device,
            **{"seq_q": 512, "qk_dim": qk_dim, "v_dim": v_dim, **shape},
            seed=76,
        )
        seq_q, seq_kv = query.size(2), key.size(2)
        mask_mod, block_mask = _head_dim_case_mask(mask_kind, seq_q, seq_kv, device)
        self._compare_backward(
            query,
            key,
            value,
            block_mask=block_mask,
            dq_accum_fp32=True,
            fp64_mask_mod=None if score_mod or grad_lse else mask_mod,
            score_mod=score_mod,
            grad_lse=grad_lse,
            flydsl_options={"bwd_FLYDSL_WIDE_SINGLE_PASS": True},
        )
        torch.manual_seed(77)
        grad_output = torch.randn(
            *query.shape[:3], v_dim, device=device, dtype=query.dtype
        )
        grads = []
        for single_pass in (True, False):
            torch._dynamo.reset()
            inputs = [t.detach().clone().requires_grad_() for t in (query, key, value)]
            with DeterministicGuard(True):
                output = torch.compile(
                    lambda q, k, v, single_pass=single_pass: flex_attention(
                        q,
                        k,
                        v,
                        block_mask=block_mask,
                        score_mod=score_mod,
                        enable_gqa=q.size(1) != k.size(1),
                        kernel_options={
                            "BACKEND": "FLYDSL",
                            "bwd_FLYDSL_WIDE_SINGLE_PASS": single_pass,
                        },
                    ),
                    fullgraph=True,
                )(*inputs)
                _, code = run_and_get_code(lambda: output.backward(grad_output))
            code = "\n".join(code)
            self.assertRegex(code, r"flydsl_fused_\w*flex_attention_backward_")
            self.assertEqual("'single_pass': True" in code, single_pass)
            grads.append([t.grad for t in inputs])
        torch.cuda.synchronize()
        for single, split in zip(*grads, strict=True):
            self.assertEqual(single, split, atol=3e-2, rtol=3e-2)

    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_per_q_head_topk_decode(self, device):
        self._require_runtime()
        batch, q_heads, kv_heads, seq_q = 2, 16, 4, 4
        seq_kv, head_dim, top_k = 4096, 128, 5
        num_kv_blocks = seq_kv // 128
        query, key, value = _make_qkv(
            device=device,
            batch=batch,
            q_heads=q_heads,
            kv_heads=kv_heads,
            seq_q=seq_q,
            seq_kv=seq_kv,
            qk_dim=head_dim,
            seed=11,
        )
        generator = torch.Generator().manual_seed(5)
        selected = torch.zeros(q_heads, num_kv_blocks, dtype=torch.int32)
        for head in range(q_heads):
            # Shared blocks stay full in the merged mask; the rest become partial.
            shared = torch.tensor([0, head // (q_heads // kv_heads) + 1])
            picked = torch.randperm(num_kv_blocks, generator=generator)[:top_k]
            selected[head, torch.cat([shared, picked])] = 1
        # Mask bytecode does not lower tensor floor division; index per token.
        selected = selected.repeat_interleave(128, dim=1).to(device)
        q_offset = seq_kv - seq_q

        def topk_mask(b, h, q_idx, kv_idx):
            # Thin a few heads inside selected blocks so they are partial.
            thinned = (h % 3 == 0) & ((kv_idx + q_idx) % 5 == 0)
            return (selected[h, kv_idx] == 1) & (q_idx + q_offset >= kv_idx) & ~thinned

        block_mask = create_block_mask(
            topk_mask, batch, q_heads, seq_q, seq_kv, device=device
        )
        self._compare_forward(
            query,
            key,
            value,
            block_mask=block_mask,
            scale=head_dim**-0.5,
            enable_gqa=True,
            return_aux=True,
        )

    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_per_q_head_decode_lists_without_mask_mod(self, device):
        # The heads of each GQA group list different blocks and the mask_mod
        # keeps everything, so only the lists keep a head off its neighbours'.
        self._require_runtime()
        q_heads, seq_kv = 8, 2048
        query, key, value = _make_qkv(
            device=device, q_heads=q_heads, kv_heads=2, seq_q=1, seq_kv=seq_kv, seed=23
        )
        heads = torch.arange(q_heads, device=device, dtype=torch.int32)
        counts = torch.ones(1, q_heads, 1, device=device, dtype=torch.int32)
        block_mask = BlockMask.from_kv_blocks(
            counts * 2,
            torch.stack([heads, heads + 8], -1).view(1, q_heads, 1, 2),
            counts,
            ((heads + 3) % 8).view(1, q_heads, 1, 1),
            BLOCK_SIZE=128,
            seq_lengths=(1, seq_kv),
            compute_q_blocks=False,
        )
        self._compare_forward(
            query, key, value, block_mask=block_mask, enable_gqa=True, return_aux=True
        )

    @parametrize(
        "mask_mod,kwargs",
        [
            subtest(
                (
                    lambda b, h, q, kv: (q >= kv) & (q - kv < 96),
                    {
                        "q_heads": 4,
                        "kv_heads": 2,
                        "return_aux": True,
                        "seed": 3,
                    },
                ),
                name="sliding_window",
            ),
            subtest(
                (
                    lambda b, h, q, kv: (q + 2044 >= kv) & (q + 2044 - kv < 96),
                    {
                        "seq": 4,
                        "seq_kv": 2048,
                        "q_heads": 4,
                        "kv_heads": 2,
                        "return_aux": True,
                    },
                ),
                name="window_decode",
            ),
            subtest(
                (
                    lambda b, h, q, kv: (torch.add(q, 64, alpha=2) >= kv)
                    & ((torch.add(q, 64, alpha=2) - kv) % (2 + h) == 0),
                    {
                        "batch": 2,
                        "q_heads": 3,
                        "seq": 512,
                        "seed": 8,
                        "mask_heads": 3,
                    },
                ),
                name="head_dependent",
            ),
        ],
    )
    def test_gfx950_public_api_supported_masks(self, device, mask_mod, kwargs):
        self._require_runtime()
        self._compare_created_mask(mask_mod, device=device, **kwargs)

    @parametrize("seq", [512])
    def test_gfx950_public_api_composed_document_mask(self, device, seq):
        self._require_runtime()
        document_ids = torch.arange(seq, device=device, dtype=torch.int32) // (seq // 2)
        document_starts = torch.tensor([0, seq // 2], device=device, dtype=torch.int32)
        document_causal = and_masks(
            lambda b, h, q_idx, kv_idx: q_idx >= kv_idx,
            lambda b, h, q_idx, kv_idx: kv_idx >= document_starts[document_ids[q_idx]],
        )
        self._compare_created_mask(
            document_causal, device=device, seq=seq, seed=4, return_aux=True
        )

    def test_gfx950_auto_keeps_flydsl_opt_in(self, device):
        self._require_runtime()

        query, key, value = _make_qkv(device=device, seed=6)

        def causal(b, h, q_idx, kv_idx):
            del b, h
            return q_idx >= kv_idx

        block_mask = create_block_mask(
            causal,
            1,
            1,
            256,
            256,
            device=device,
            BLOCK_SIZE=128,
        )

        def run(q, k, v):
            return flex_attention(
                q,
                k,
                v,
                block_mask=block_mask,
                kernel_options={"BACKEND": "AUTO"},
            )

        torch._dynamo.reset()
        output, code = run_and_get_code(
            torch.compile(run, fullgraph=True),
            query,
            key,
            value,
        )
        torch.cuda.synchronize()

        self.assertNotIn(_FUSED_FORWARD, "\n".join(code))
        self.assertRegex("\n".join(code), r"triton_tem_fused\w*flex_attention")
        reference = torch.nn.functional.scaled_dot_product_attention(
            query.float(), key.float(), value.float(), is_causal=True
        ).to(query.dtype)
        self.assertEqual(output, reference, atol=0.025, rtol=0.025)

    @parametrize(
        *_paired(
            ("mod_name", _RUNTIME_SCORE_MODS),
            (
                "backward,causal",
                [
                    subtest((False, False), name="forward"),
                    subtest((True, True), name="backward_causal"),
                    subtest((False, True), name="forward_causal"),
                    subtest((True, False), name="backward"),
                ],
            ),
        )
    )
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_score_mod(self, device, backward, mod_name, causal):
        self._require_runtime()
        query, key, value = _make_qkv(
            device=device, seq_q=512, seed=55 if backward else 51
        )
        block_mask = None
        if causal:
            block_mask = create_block_mask(
                lambda b, h, q_idx, kv_idx: q_idx >= kv_idx,
                1,
                1,
                512,
                512,
                device=device,
            )
        score_mod = _runtime_score_mod(mod_name, device, heads=2, seq=512)
        if backward:
            self._compare_backward(
                query,
                key,
                value,
                block_mask=block_mask,
                dq_accum_fp32=True,
                score_mod=score_mod,
            )
        else:
            self._compare_forward(
                query,
                key,
                value,
                block_mask=block_mask,
                score_mod=score_mod,
                return_aux=True,
            )

    @parametrize(
        *_paired(
            ("shape", ["gqa", "mqa", "cross"]),
            ("mod_name", ["alibi", "softcap", "head_slopes"]),
            ("backward", _DIRECTIONS),
        )
    )
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_score_mod_shapes(self, device, backward, shape, mod_name):
        self._require_runtime()
        query, key, value = _make_qkv(
            device=device,
            seq_q=256,
            seed=60 if backward else 61,
            **_SCORE_MOD_SHAPES[shape],
        )
        score_mod = _runtime_score_mod(
            mod_name, device, heads=query.size(1), seq=key.size(2)
        )
        if backward:
            self._compare_backward(
                query,
                key,
                value,
                block_mask=None,
                dq_accum_fp32=True,
                score_mod=score_mod,
            )
        else:
            self._compare_forward(
                query,
                key,
                value,
                enable_gqa=query.size(1) != key.size(1),
                score_mod=score_mod,
                return_aux=True,
            )

    @parametrize("mod_name", ["head_slopes"])
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_decode_score_mod(self, device, mod_name):
        self._require_runtime()
        query, key, value = _make_qkv(
            device=device, q_heads=8, kv_heads=2, seq_q=4, seq_kv=1024, seed=52
        )
        self._compare_forward(
            query,
            key,
            value,
            enable_gqa=True,
            score_mod=_runtime_score_mod(mod_name, device, heads=8, seq=1024),
            return_aux=True,
        )

    def test_gfx950_score_mod_math_lowers(self, device):
        # Every op at unit weight, so a mislowered one shifts scores by O(1).
        self._require_runtime()
        query, key, value = _make_qkv(device=device, seq_q=256, seed=61)

        def score_mod(score, b, h, q_idx, kv_idx):
            u = torch.tanh(score) * 0.9
            ops = (torch.exp, torch.expm1, torch.log1p, torch.asin, torch.acos)
            ops += (torch.atanh, torch.sinh, torch.cosh, torch.tan, torch.erfinv)
            total = sum(op(u) for op in ops) + torch.acosh(1 + u * u)
            ops = (torch.atan, torch.erf, torch.erfc, torch.asinh, torch.sigmoid)
            ops += (torch.exp2, torch.sin, torch.cos, torch.floor, torch.ceil)
            ops += (torch.trunc, torch.round)
            total = total + sum(op(score) for op in ops)
            positive = 1 + u * u
            ops = (torch.log, torch.log2, torch.log10, torch.sqrt, torch.rsqrt)
            ops += (torch.reciprocal, torch.lgamma)
            total = total + sum(op(positive) for op in ops)
            total = total + torch.pow(positive, 1.5) + torch.atan2(score, positive)
            return score + total + torch.sinh(u * 3)

        self._compare_forward(query, key, value, score_mod=score_mod)

    def test_gfx950_score_mod_scalar_capture(self, device):
        self._require_runtime()
        query, key, value = _make_qkv(device=device, seq_q=256, seed=59)

        def softcap(cap):
            return lambda score, b, h, q_idx, kv_idx: cap * torch.tanh(score / cap)

        expected = self._compare_forward(
            query, key, value, score_mod=softcap(torch.tensor(20.0, device=device))
        )
        # Triton cannot read a CPU scalar capture; compare against the device one.
        actual, code = run_and_get_code(
            torch.compile(
                lambda q, k, v: flex_attention(
                    q,
                    k,
                    v,
                    score_mod=softcap(torch.tensor(20.0)),
                    kernel_options={"BACKEND": "FLYDSL"},
                ),
                fullgraph=True,
            ),
            query,
            key,
            value,
        )
        self.assertIn(_FUSED_FORWARD, "\n".join(code))
        self.assertEqual(actual, expected)
        with self.assertRaisesRegex(
            torch._inductor.exc.InductorError, "scalar captures narrower than float64"
        ):
            torch.compile(
                lambda q, k, v: flex_attention(
                    q,
                    k,
                    v,
                    score_mod=softcap(
                        torch.tensor(20.0, dtype=torch.float64, device=device)
                    ),
                    kernel_options={"BACKEND": "FLYDSL"},
                ),
                fullgraph=True,
            )(query, key, value)

    @torch._inductor.config.patch(
        {"fx_graph_cache": False, "emulate_precision_casts": True}
    )
    def test_gfx950_score_mod_emulated_casts_round(self, device):
        self._require_runtime()
        query, key, value = _make_qkv(device=device, seq_q=512, seed=61)

        def rounding_error(score, b, h, q_idx, kv_idx):
            scaled = score * 37.3 + q_idx * 0.01
            return score + 4.0 * (scaled.to(torch.bfloat16) - scaled)

        # Each kernel flips some bf16 roundings, which move a score by 4 ulps.
        self._compare_forward(query, key, value, score_mod=rounding_error, atol=0.06)

    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_score_mod_masks_whole_rows(self, device):
        self._require_runtime()
        query, key, value = _make_qkv(device=device, seq_q=256, seed=53)

        def drop_late_rows(score, b, h, q_idx, kv_idx):
            return torch.where(q_idx < 128, score, -float("inf"))

        output, aux = self._compare_forward(
            query, key, value, score_mod=drop_late_rows, return_aux=True
        )
        self.assertEqual(output[:, :, 128:], torch.zeros_like(output[:, :, 128:]))
        self.assertTrue(torch.isneginf(aux.lse[:, :, 128:]).all())

    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_score_mod_with_captured_mask_buffer(self, device):
        self._require_runtime()
        query, key, value = _make_qkv(device=device, seq_q=512, seed=54)
        document = (torch.arange(512, device=device) // 192).to(torch.int32)
        slopes = torch.rand(2, device=device)

        def same_document(b, h, q_idx, kv_idx):
            return document[q_idx] == document[kv_idx]

        block_mask = create_block_mask(
            same_document, 1, 1, 512, 512, device=device, BLOCK_SIZE=128
        )
        self._compare_forward(
            query,
            key,
            value,
            block_mask=block_mask,
            score_mod=lambda score, b, h, q_idx, kv_idx: score
            + slopes[h] * (kv_idx - q_idx),
            return_aux=True,
        )

    @parametrize(*_paired(("case", ["decode", "backward"]), ("count", [16])))
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_many_captures(self, device, count, case):
        self._require_runtime()
        seq_q = 4 if case == "decode" else 512
        query, key, value = _make_qkv(
            device=device, q_heads=8, kv_heads=2, seq_q=seq_q, seq_kv=512, seed=56
        )
        generator = torch.Generator().manual_seed(count)
        dtypes = (torch.int32, torch.int64, torch.int16, torch.uint8, torch.bool)
        documents = [
            torch.randint(0, 4, (512,), generator=generator)
            .sort()
            .values.to(device, dtypes[index % 5])
            for index in range(count // 2)
        ]
        biases = [
            torch.randn(512, generator=generator).to(
                device, (torch.float32, torch.bfloat16)[index % 2]
            )
            for index in range(count - count // 2)
        ]
        # Read at both [q, kv] and [kv, q]: two slots of one capture.
        pair = torch.randn(512, 512, generator=generator).to(device)

        def mask_mod(b, h, q_idx, kv_idx):
            allowed = q_idx + (512 - seq_q) >= kv_idx
            for index, document in enumerate(documents):
                same = document[q_idx] == document[kv_idx]
                allowed = (allowed | same) if index % 3 == 2 else (allowed & same)
            return allowed | (q_idx + (512 - seq_q) == kv_idx)

        def score_mod(score, b, h, q_idx, kv_idx):
            for index, bias in enumerate(biases):
                score = score + 0.1 * bias[kv_idx if index % 2 else q_idx]
            return score + 0.1 * (pair[q_idx, kv_idx] - pair[kv_idx, q_idx])

        block_mask = create_block_mask(
            mask_mod, 1, 1, seq_q, 512, device=device, BLOCK_SIZE=128
        )
        if case == "backward":
            self._compare_backward(
                query,
                key,
                value,
                block_mask=block_mask,
                dq_accum_fp32=True,
                score_mod=score_mod,
                grad_lse=True,
            )
            return
        self._compare_forward(
            query,
            key,
            value,
            block_mask=block_mask,
            score_mod=score_mod,
            enable_gqa=True,
            return_aux=True,
        )

    @parametrize(
        *_paired(
            (
                "mod,table",
                [
                    subtest(("score_mod", False), name="score_mod"),
                    subtest(("score_mod", True), name="score_mod_table"),
                    subtest(("mask_mod", False), name="mask_mod"),
                    subtest(("mask_mod", True), name="mask_mod_table"),
                ],
            ),
            ("seq_kv", [777, 776]),
        )
    )
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_one_hot_capture(self, device, mod, table, seq_kv):
        # A capture that is zero but for one large entry at [Sq - 1, Sk - 1]:
        # a load that misaligns or overruns a row moves it. Rows of an odd Sk
        # fail the 4-alignment of four-key vector loads; Sk = 776 takes them.
        self._require_runtime()
        seq_q = 256
        query, key, value = _make_qkv(
            device=device, seq_q=seq_q, seq_kv=seq_kv, seed=57
        )
        dtype = torch.float32 if mod == "score_mod" else torch.int32
        one_hot = torch.zeros(seq_q, seq_kv, device=device, dtype=dtype)
        one_hot[-1, -1] = 30 if mod == "score_mod" else 1 << 20
        # Four more captures put the build on the capture table.
        zeros = [
            torch.zeros(seq_kv, device=device, dtype=dtype) for _ in range(4 * table)
        ]
        if mod == "score_mod":

            def score_mod(score, b, h, q_idx, kv_idx):
                for zero in zeros:
                    score = score + zero[kv_idx]
                return score + one_hot[q_idx, kv_idx]

            self._compare_forward(
                query, key, value, score_mod=score_mod, return_aux=True
            )
            return

        def mask_mod(b, h, q_idx, kv_idx):
            keep = one_hot[q_idx, kv_idx] == 0
            for zero in zeros:
                keep = keep & (zero[kv_idx] == 0)
            return keep

        block_mask = create_block_mask(
            mask_mod, 1, 1, seq_q, seq_kv, device=device, BLOCK_SIZE=128
        )
        self._compare_forward(query, key, value, block_mask=block_mask, return_aux=True)

    @parametrize(
        "batch,q_heads,kv_heads,seq_q,seq_kv,captures,expand_kv",
        [
            subtest((2, 8, 2, 333, 1000, False, False), name="gqa_ragged_cross"),
            subtest((2, 8, 2, 4, 1024, True, False), name="gqa_decode_captures"),
            subtest((2, 8, 2, 512, 512, False, True), name="expanded_gqa"),
        ],
    )
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_broadcast_kv_batch(
        self, device, batch, q_heads, kv_heads, seq_q, seq_kv, captures, expand_kv
    ):
        self._require_runtime()
        query, key, value = _make_qkv(
            device=device,
            batch=batch,
            q_heads=q_heads,
            kv_heads=kv_heads,
            seq_q=seq_q,
            seq_kv=seq_kv,
            seed=61,
        )
        key, value = key[:1].contiguous(), value[:1].contiguous()
        offset = seq_kv - seq_q
        document = (torch.arange(seq_kv, device=device) // 160).to(torch.int32)
        bias = torch.randn(batch, seq_kv, device=device)

        def mask_mod(b, h, q_idx, kv_idx):
            allowed = q_idx + offset >= kv_idx
            if captures:
                allowed = allowed & (
                    (document[q_idx + offset] == document[kv_idx])
                    | (q_idx + offset == kv_idx)
                )
            return allowed

        def score_mod(score, b, h, q_idx, kv_idx):
            return score + 0.5 * bias[b, kv_idx]

        block_mask = create_block_mask(
            mask_mod, 1 if expand_kv else batch, 1, seq_q, seq_kv, device=device
        )
        self._compare_backward(
            query,
            key,
            value,
            block_mask=block_mask,
            dq_accum_fp32=True,
            score_mod=score_mod if captures else None,
            expand_kv=expand_kv,
        )

    @parametrize(
        "q_heads,kv_heads,seq_q,expanded",
        [
            subtest((32, 8, 4, False), name="gqa_decode"),
            subtest((4, 4, 1, True), name="split_kv_expanded"),
        ],
    )
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_broadcast_kv_batch_forward(
        self, device, q_heads, kv_heads, seq_q, expanded
    ):
        self._require_runtime()
        batch, seq_kv = 4, 4096
        query, key, value = _make_qkv(
            device=device,
            batch=batch,
            q_heads=q_heads,
            kv_heads=kv_heads,
            seq_q=seq_q,
            seq_kv=seq_kv,
            seed=62,
        )
        key, value = key[:1], value[:1]
        if expanded:
            key, value = (t.expand(batch, -1, -1, -1) for t in (key, value))
        block_mask = create_block_mask(
            lambda b, h, q, kv: (q + seq_kv - seq_q >= kv) & (kv % 5 != 3),
            1 if expanded else batch,
            1,
            seq_q,
            seq_kv,
            device=device,
        )
        self._compare_forward(
            query,
            key,
            value,
            block_mask=block_mask,
            enable_gqa=q_heads != kv_heads,
            return_aux=True,
        )

    @parametrize(
        "batch,q_heads,kv_heads,seq_q,seq_kv,head_dims,kv_batch",
        [
            subtest((1, 4, 2, 1000, 1000, (192, 128), 1), name="gqa_ragged_d192"),
            subtest((2, 8, 2, 4, 1024, (128, 128), 2), name="gqa_decode"),
        ],
    )
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_non_contiguous_head_dim(
        self, device, batch, q_heads, kv_heads, seq_q, seq_kv, head_dims, kv_batch
    ):
        self._require_runtime()
        query, key, value = (
            t.transpose(2, 3).contiguous().transpose(2, 3)
            for t in _make_qkv(
                device=device,
                batch=batch,
                q_heads=q_heads,
                kv_heads=kv_heads,
                seq_q=seq_q,
                seq_kv=seq_kv,
                qk_dim=head_dims[0],
                v_dim=head_dims[1],
                seed=63,
            )
        )
        key, value = key[:kv_batch], value[:kv_batch]
        self.assertNotEqual(query.stride(-1), 1)
        block_mask = _bottom_right_mask(
            seq_q, seq_kv, device, batch=batch if kv_batch != batch else 1
        )
        self._compare_backward(
            query, key, value, block_mask=block_mask, dq_accum_fp32=True
        )

    @parametrize(
        "q_heads,kv_heads,seq_q,head_dims,backward",
        [
            subtest((32, 8, 4, (128, 128), True), name="gqa_d128"),
            subtest((4, 4, 1, (128, 128), False), name="split_kv"),
        ],
    )
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_strided_decode(
        self, device, q_heads, kv_heads, seq_q, head_dims, backward
    ):
        self._require_runtime()
        seq_kv = 4096
        query, key, value = _make_qkv(
            device=device,
            batch=2,
            q_heads=q_heads,
            kv_heads=kv_heads,
            seq_q=seq_q,
            seq_kv=seq_kv,
            qk_dim=head_dims[0],
            v_dim=head_dims[1],
            seed=64,
            transposed=True,
        )
        block_mask = _bottom_right_mask(seq_q, seq_kv, device)
        if backward:
            self._compare_backward(
                query, key, value, block_mask=block_mask, dq_accum_fp32=True
            )
            return
        self._compare_forward(
            query,
            key,
            value,
            block_mask=block_mask,
            enable_gqa=q_heads != kv_heads,
            return_aux=True,
        )

    @parametrize(
        "shape,case,split_kv,dtype",
        [
            subtest(
                ((4, 32, 8, 1, 65613), "causal", True, torch.bfloat16),
                name="b4_gqa_ragged_bf16",
                decorators=[largeTensorTest("24GB")],
            ),
            subtest(
                ((3, 8, 2, 2, 10000), "lists", 7, torch.bfloat16),
                name="b3_lists_empty_splits_bf16",
            ),
            subtest(
                ((2, 4, 4, 1, 20000), "document_bias", 5, torch.bfloat16),
                name="b2_document_bias_bf16",
            ),
            subtest(
                ((2, 8, 4, 3, 8192), "bshd", 6, torch.bfloat16),
                name="b2_bshd_bf16",
            ),
        ],
    )
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_split_kv_decode(self, device, shape, case, split_kv, dtype):
        self._require_runtime()
        batch, q_heads, kv_heads, seq_q, seq_kv = shape
        query, key, value = _make_qkv(
            device=device,
            batch=batch,
            q_heads=q_heads,
            kv_heads=kv_heads,
            seq_q=seq_q,
            seq_kv=seq_kv,
            dtype=dtype,
            seed=65,
            transposed=case == "bshd",
        )
        block_mask = reference_block_mask = score_mod = None
        if case in ("causal", "bshd"):
            block_mask = _bottom_right_mask(seq_q, seq_kv, device)
        elif case == "lists":
            generator = torch.Generator().manual_seed(66)
            lists = list(
                _random_block_lists(
                    generator, batch, kv_heads, 1, -(-seq_kv // 128), garbage=0
                )
            )
            lists[0][1, 1] = lists[2][1, 1] = 0

            def from_lists(lists):
                return BlockMask.from_kv_blocks(
                    *(t.to(device) for t in lists),
                    BLOCK_SIZE=128,
                    mask_mod=lambda b, h, q, kv: (q + 2 * kv + h) % 3 != 0,
                    seq_lengths=(seq_q, seq_kv),
                )

            block_mask = from_lists(lists)
            reference_block_mask = from_lists(_sorted_block_lists(lists))
        elif case == "document_bias":
            documents = (torch.arange(seq_kv, device=device) * 7 // seq_kv).to(
                torch.int32
            )
            bias = torch.randn(q_heads, seq_kv, device=device)

            def mask_mod(b, h, q_idx, kv_idx):
                return documents[kv_idx] != (b + h) % 7

            def score_mod(score, b, h, q_idx, kv_idx):
                return score + bias[h, kv_idx]

            block_mask = create_block_mask(
                mask_mod, batch, q_heads, seq_q, seq_kv, device=device, BLOCK_SIZE=128
            )
        self._compare_forward(
            query,
            key,
            value,
            block_mask=block_mask,
            reference_block_mask=reference_block_mask,
            enable_gqa=q_heads != kv_heads,
            return_aux=True,
            score_mod=score_mod,
            flydsl_options={"FLYDSL_SPLIT_KV": split_kv},
        )

    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_split_kv_dynamic_runs_unsplit(self, device):
        self._require_runtime()
        query, key, value = _make_qkv(device=device, seq_q=4, seq_kv=8192, seed=19)
        compiled = torch.compile(
            lambda q, k, v: flex_attention(
                q, k, v, kernel_options={"BACKEND": "FLYDSL", "FLYDSL_SPLIT_KV": True}
            ),
            fullgraph=True,
            dynamic=True,
        )
        torch._dynamo.reset()
        with (
            self.assertLogs(flex_flydsl_attention.perf_hint_log, "INFO") as logs,
            _forward_configs() as configs,
        ):
            output, code = run_and_get_code(compiled, query, key, value)
        self.assertIn(_FUSED_FORWARD, "\n".join(code))
        self.assertEqual(configs[-1].kv_splits, 1)
        self.assertIn(
            "ignores FLYDSL_SPLIT_KV: dynamic batch, head or sequence sizes",
            "\n".join(logs.output),
        )
        reference = torch.nn.functional.scaled_dot_product_attention(
            query.float(), key.float(), value.float()
        ).to(query.dtype)
        self.assertEqual(output, reference, atol=0.025, rtol=0.025)

    @parametrize(
        "score_mod",
        [
            subtest(lambda s, b, h, q, kv: 0.5 * torch.abs(s), name="abs"),
            subtest(lambda s, b, h, q, kv: s + torch.sign(s - 0.25), name="sign"),
        ],
    )
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_sign_score_mod_backward(self, device, score_mod):
        # The gradient of abs is sign.
        self._require_runtime()
        query, key, value = _make_qkv(device=device, seed=31)
        self._compare_backward(
            query,
            key,
            value,
            block_mask=None,
            dq_accum_fp32=True,
            score_mod=score_mod,
        )

    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_identity_score_mod_with_capture_backward(self, device):
        # The capture is lifted but unread, so the score graph is the identity.
        self._require_runtime()
        query, key, value = _make_qkv(device=device, seed=33)
        bias = torch.randn(query.size(2), device=device)
        self._compare_backward(
            query,
            key,
            value,
            block_mask=None,
            dq_accum_fp32=True,
            score_mod=lambda s, b, h, q_idx, kv_idx: (bias[q_idx], s)[1],
        )

    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_backward_falls_back_for_unsupported_gradient_op(self, device):
        # The forward of abs runs FlyDSL; without sign its gradient cannot.
        self._require_runtime()
        from torch._inductor.codegen.flydsl.flydsl_flex_kernel import FlyDSLModOps

        def no_sign(self, x):
            raise NotImplementedError

        query, key, value = _make_qkv(device=device, seed=32)
        grad_output = torch.randn_like(query)
        grads = []
        for backend in ("FLYDSL", "TRITON"):
            torch._dynamo.reset()
            counters.clear()
            inputs = [t.detach().clone().requires_grad_() for t in (query, key, value)]
            compiled = torch.compile(
                lambda q, k, v, backend=backend: flex_attention(
                    q,
                    k,
                    v,
                    score_mod=lambda s, b, h, q_idx, kv_idx: 0.5 * torch.abs(s),
                    kernel_options={"BACKEND": backend},
                ),
                fullgraph=True,
            )
            with mock.patch.object(FlyDSLModOps, "sign", no_sign):
                output, code = run_and_get_code(compiled, *inputs)
                _, backward_code = run_and_get_code(
                    lambda: output.backward(grad_output)
                )
            if backend == "FLYDSL":
                self.assertIn("flydsl_fused_", "\n".join(code))
                self.assertNotIn("flydsl_fused_", "\n".join(backward_code))
                self.assertEqual(counters["inductor"]["flydsl_flex_bwd_fallback"], 1)
            grads.append([t.grad for t in inputs])
        for flydsl_grad, triton_grad in zip(*grads, strict=True):
            self.assertEqual(flydsl_grad, triton_grad, atol=2e-2, rtol=2e-2)

    @parametrize(
        "op,score_mod",
        [
            subtest(
                ("hypot", lambda s, b, h, q, kv: torch.hypot(s, s - 1.0)),
                name="hypot",
            ),
            subtest(
                ("nextafter", lambda s, b, h, q, kv: torch.nextafter(s, s + 1.0)),
                name="nextafter",
            ),
        ],
    )
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_unsupported_score_mod_op_names_it(self, device, op, score_mod):
        self._require_runtime()
        query, key, value = _make_qkv(device=device, seed=3)
        compiled = torch.compile(
            lambda q, k, v: flex_attention(
                q, k, v, score_mod=score_mod, kernel_options={"BACKEND": "FLYDSL"}
            ),
            fullgraph=True,
        )
        torch._dynamo.reset()
        with self.assertRaisesRegex(
            torch._inductor.exc.InductorError,
            f"(?s){op} has no FlyDSL lowering.*Use BACKEND='TRITON'",
        ):
            compiled(query, key, value)

    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_dynamic_floor_division_score_mod(self, device):
        self._require_runtime()

        def attention(q, k, v, backend):
            boundary = (q.size(2) + 3) // 4

            def score_mod(score, b, h, q_idx, kv_idx):
                return torch.where(kv_idx < boundary, score + 8.0, score)

            options = None if backend is None else {"BACKEND": backend}
            return flex_attention(q, k, v, score_mod=score_mod, kernel_options=options)

        compiled = torch.compile(attention, fullgraph=True, dynamic=True)
        torch._dynamo.reset()
        for seq in (256, 384):
            query, key, value = _make_qkv(device=device, seq_q=seq, qk_dim=64, v_dim=64)
            reference = attention(*(t.float() for t in (query, key, value)), None)
            output, code = run_and_get_code(compiled, query, key, value, "FLYDSL")
            if seq == 256:
                self.assertIn("flydsl_fused_", "\n".join(code))
            self.assertEqual(output.float(), reference, atol=2e-2, rtol=2e-2)

    @parametrize("split", (False, None))
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_dynamic_backward_keys_strides(self, device, split):
        # Backward kernels for contiguous and packed Q/K/V differ only in their
        # strides, which the FlyDSL cache key must still tell apart; and the
        # fused no-mask backward runs no kernels besides FlyDSL's.
        self._require_runtime()
        options = {"BACKEND": "FLYDSL", "FLYDSL_SPLIT_BACKWARD": split}

        def attention(q, k, v):
            return flex_attention(q, k, v, kernel_options=options)

        compiled = torch.compile(attention, fullgraph=True, dynamic=True)
        torch._dynamo.reset()
        torch.manual_seed(0)
        shape = (2, 4, 1024, 128)

        def randn(*size):
            return torch.randn(*size, device=device, dtype=torch.bfloat16)

        grad_output = randn(*shape)
        packed = randn(*shape[:3], 3 * shape[3]).split(shape[3], dim=-1)
        counters.clear()
        for index, inputs in enumerate(([randn(*shape) for _ in range(3)], packed)):
            inputs = [t.detach().requires_grad_() for t in inputs]
            _, code = run_and_get_code(lambda: compiled(*inputs).backward(grad_output))
            if index == 0 and split is None:
                self.assertIn("build_split_bwd_dq", code[-1])
            elif index == 0:
                # Without a BlockMask, nothing fills the backward's block lists.
                self.assertIn(_FUSED_BACKWARD, code[-1])
                self.assertNotIn("@triton.jit", code[-1])
            references = [t.detach().float().requires_grad_() for t in inputs]
            flex_attention(*references).backward(grad_output.float())
            for tensor, reference in zip(inputs, references, strict=True):
                self.assertEqual(
                    tensor.grad.float(), reference.grad, atol=2e-2, rtol=2e-2
                )
        self.assertEqual(counters["inductor"]["flydsl_flex_bwd_fallback"], 0)

    @parametrize("head_dims", [(192, 128)])
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_backward_head_capture_wide_qk(self, device, head_dims):
        # A tile-uniform capture under a causal BlockMask, above QK 128.
        self._require_runtime()
        qk_head_dim, value_head_dim = head_dims
        heads, seq_len = 4, 1024
        bias = torch.full((heads,), 3.0, device=device)

        def score_mod(score, b, h, q_idx, kv_idx):
            return score + bias[h] * 0.1

        def causal(b, h, q_idx, kv_idx):
            return q_idx >= kv_idx

        block_mask = create_block_mask(
            causal, None, None, seq_len, seq_len, device=device
        )

        def attention(q, k, v):
            return flex_attention(
                q,
                k,
                v,
                score_mod=score_mod,
                block_mask=block_mask,
                kernel_options={"BACKEND": "FLYDSL"},
            )

        compiled = torch.compile(attention, fullgraph=True)
        torch.manual_seed(0)

        def randn(dim, grad=True):
            tensor = torch.randn(
                1, heads, seq_len, dim, device=device, dtype=torch.bfloat16
            )
            return tensor.requires_grad_(grad)

        inputs = [randn(qk_head_dim), randn(qk_head_dim), randn(value_head_dim)]
        grad_output = randn(value_head_dim, grad=False)
        references = [t.detach().float().requires_grad_() for t in inputs]
        attention_ref = functools.partial(
            flex_attention, score_mod=score_mod, block_mask=block_mask
        )
        attention_ref(*references).backward(grad_output.float())
        counters.clear()
        for _ in range(2):
            for tensor in inputs:
                tensor.grad = None
            compiled(*inputs).backward(grad_output)
            for tensor, reference in zip(inputs, references, strict=True):
                self.assertEqual(
                    tensor.grad.float(), reference.grad, atol=2e-2, rtol=2e-2
                )
        self.assertEqual(counters["inductor"]["flydsl_flex_bwd_fallback"], 0)

    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_score_mod_reads_two_views_of_one_capture(self, device):
        self._require_runtime()
        query, key, value = _make_qkv(device=device, seed=41)
        table = torch.randn(4, 256, device=device)

        def attention(q, k, v, table, kernel_options=None):
            keys, queries = table[1], table[3]
            return flex_attention(
                q,
                k,
                v,
                score_mod=lambda s, b, h, q_idx, kv_idx: s
                + keys[kv_idx]
                - 0.5 * queries[q_idx],
                kernel_options=kernel_options,
            )

        compiled = torch.compile(attention, fullgraph=True)
        grad_output = torch.randn_like(query)
        inputs = [t.clone().requires_grad_() for t in (query, key, value)]
        counters.clear()
        output = compiled(*inputs, table, kernel_options={"BACKEND": "FLYDSL"})
        output.backward(grad_output)
        self.assertEqual(counters["inductor"]["flydsl_flex_bwd_fallback"], 0)
        references = [t.detach().float().requires_grad_() for t in inputs]
        reference = attention(*references, table)
        reference.backward(grad_output.float())
        self.assertEqual(output.float(), reference, atol=2e-2, rtol=2e-2)
        for tensor, expected in zip(inputs, references, strict=True):
            self.assertEqual(tensor.grad.float(), expected.grad, atol=5e-2, rtol=2e-2)

    @torch._inductor.config.patch({"fx_graph_cache": False})
    @parametrize("offset", ["difference", "floordiv"])
    def test_gfx950_dynamic_mask_reads_sequence_lengths(self, device, offset):
        # A mask_mod reading Sk - Sq, or a FloorDiv of Sk the mask program
        # cannot compute, takes it at runtime rather than recompiling per length.
        self._require_runtime()

        def offset_of(seq_q, seq_kv):
            if offset == "difference":
                return seq_kv - seq_q
            return seq_kv // 2 - 128

        def attention(q, k, v):
            offset = offset_of(q.size(2), k.size(2))

            def mask_mod(b, h, q_idx, kv_idx):
                return kv_idx <= q_idx + offset

            block_mask = create_block_mask(
                mask_mod, 1, 1, q.size(2), k.size(2), device=device
            )
            return flex_attention(
                q, k, v, block_mask=block_mask, kernel_options={"BACKEND": "FLYDSL"}
            )

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(attention, backend=counter, dynamic=True)
        torch._dynamo.reset()
        torch.manual_seed(0)
        for kv_len in (512, 640, 896):

            def randn(length, grad=True):
                tensor = torch.randn(
                    1, 2, length, 128, device=device, dtype=torch.bfloat16
                )
                return tensor.requires_grad_(grad)

            inputs = [randn(256), randn(kv_len), randn(kv_len)]
            grad_output = randn(256, grad=False)
            if kv_len == 512:
                # run_and_get_code recompiles; the dynamic backward compiles
                # with the forward.
                output, code = run_and_get_code(compiled, *inputs)
                code = "\n".join(code)
                self.assertIn("flydsl_fused_flex_attention_", code)
                self.assertIn("flydsl_fused_flex_attention_backward_", code)
            else:
                output = compiled(*inputs)
            output.backward(grad_output)
            references = [t.detach().float().requires_grad_() for t in inputs]
            q_idx = torch.arange(256, device=device)[:, None]
            kv_idx = torch.arange(kv_len, device=device)[None]
            reference = torch.nn.functional.scaled_dot_product_attention(
                *references, attn_mask=kv_idx <= q_idx + offset_of(256, kv_len)
            )
            reference.backward(grad_output.float())
            self.assertEqual(output.float(), reference, atol=2e-2, rtol=2e-2)
            for tensor, expected in zip(inputs, references, strict=True):
                self.assertEqual(
                    tensor.grad.float(), expected.grad, atol=2e-2, rtol=2e-2
                )
        self.assertEqual(counter.frame_count, 1)

    @parametrize("mask_heads", [8])
    @parametrize("block_size", [64, 256])
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_dynamic_gqa_decode_merged_mask(
        self, device, mask_heads, block_size
    ):
        self._require_runtime()

        def attention(q, k, v, block_mask):
            return flex_attention(
                q,
                k,
                v,
                block_mask=block_mask,
                enable_gqa=True,
                kernel_options={"BACKEND": "FLYDSL"},
            )

        compiled = torch.compile(attention, fullgraph=True, dynamic=True)
        torch._dynamo.reset()
        for seq_q, seq_kv in ((4, 3000), (8, 2200)):

            def mask_mod(b, h, q_idx, kv_idx):
                return kv_idx <= seq_kv - seq_q + q_idx

            block_mask = create_block_mask(
                mask_mod, 2, mask_heads, seq_q, seq_kv, device, BLOCK_SIZE=block_size
            )
            query = torch.randn(2, 8, seq_q, 128, device=device, dtype=torch.bfloat16)
            key, value = (
                torch.randn(2, 2, seq_kv, 128, device=device, dtype=torch.bfloat16)
                for _ in range(2)
            )
            reference = flex_attention(
                *(t.float() for t in (query, key, value)),
                block_mask=block_mask,
                enable_gqa=True,
            )
            output = compiled(query, key, value, block_mask)
            self.assertEqual(output.float(), reference, atol=2e-2, rtol=2e-2)

    @parametrize(
        "batch,seq_q", [subtest((0, 4), name="batch"), subtest((1, 0), name="seq_q")]
    )
    @parametrize("split_kv", [False, True])
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_empty_forward_raises(self, device, batch, seq_q, split_kv):
        self._require_runtime()
        query, key, value = (
            torch.randn(batch, 2, length, 128, device=device, dtype=torch.bfloat16)
            for length in (seq_q, 8192, 8192)
        )
        compiled = torch.compile(
            lambda q, k, v: flex_attention(
                q,
                k,
                v,
                kernel_options={"BACKEND": "FLYDSL", "FLYDSL_SPLIT_KV": split_kv},
            ),
            fullgraph=True,
        )
        torch._dynamo.reset()
        with self.assertRaisesRegex(
            torch._inductor.exc.InductorError, "requires positive B, Sq and Sk"
        ):
            compiled(query, key, value)

    @parametrize(
        "grad_lse,dtype",
        [
            (False, torch.bfloat16),
            (True, torch.bfloat16),
            (False, torch.float16),
            (True, torch.float16),
        ],
    )
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_split_kv_backward(self, device, grad_lse, dtype):
        # The backward reads the merged LSE of the split forward.
        self._require_runtime()
        seq_q, seq_kv = 4, 8192
        query, key, value = _make_qkv(
            device=device,
            batch=2,
            q_heads=8,
            kv_heads=2,
            seq_q=seq_q,
            seq_kv=seq_kv,
            dtype=dtype,
            seed=67,
        )
        self._compare_backward(
            query,
            key,
            value,
            block_mask=_bottom_right_mask(seq_q, seq_kv, device),
            dq_accum_fp32=True,
            grad_lse=grad_lse,
            flydsl_options={"FLYDSL_SPLIT_KV": True},
        )

    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_softcap_backward_matches_fp64(self, device):
        self._require_runtime()
        query, key, value = _make_qkv(device=device, seq_q=256, seed=56)
        inputs = [t.detach().clone().requires_grad_() for t in (query, key, value)]
        torch.manual_seed(57)
        grad_output = torch.randn_like(value)
        # A cap near the scores' scale, so tanh saturates rather than passing
        # them through.
        cap = 2.0

        def softcap(score, b, h, q_idx, kv_idx):
            return cap * torch.tanh(score / cap)

        compiled = torch.compile(
            lambda q, k, v: flex_attention(
                q, k, v, score_mod=softcap, kernel_options={"BACKEND": "FLYDSL"}
            ),
            fullgraph=True,
        )
        output, forward_code = run_and_get_code(compiled, *inputs)
        grads, backward_code = run_and_get_code(
            lambda: torch.autograd.grad(output, inputs, grad_output)
        )
        self.assertIn(_FUSED_FORWARD, "\n".join(forward_code))
        self.assertIn(_FUSED_BACKWARD, "\n".join(backward_code))
        reference_inputs = [
            t.detach().double().requires_grad_() for t in (query, key, value)
        ]
        q64, k64, v64 = reference_inputs
        scores = cap * torch.tanh((q64 @ k64.transpose(-2, -1)) * 128**-0.5 / cap)
        reference = scores.softmax(-1) @ v64
        reference_grads = torch.autograd.grad(
            reference, reference_inputs, grad_output.double()
        )
        for grad, reference_grad in zip(grads, reference_grads):
            self.assertEqual(grad.double(), reference_grad, atol=0.04, rtol=0.03)

    @parametrize(
        "dtype,value,seq,dualwave",
        [
            subtest((torch.bfloat16, 133120.0, 1024, False), name="bf16_seq1024"),
            subtest((torch.float16, 32768.0, 1000, True), name="fp16_seq1000_dualwave"),
        ],
    )
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_large_logits_match_fp64(self, device, dtype, value, seq, dualwave):
        # Q = K = V filled with one value gives equal, large logits.
        self._require_runtime()
        query, key, value_tensor = (
            torch.full((1, seq, 2, 128), value, device=device, dtype=dtype).transpose(
                1, 2
            )
            for _ in range(3)
        )
        if dualwave:
            inputs, output, _, code, _ = self._run_flydsl_forward(
                query,
                key,
                value_tensor,
                None,
                force_dualwave=True,
                requires_grad=True,
                scale=0.125,
            )
            self.assertIn(_DUALWAVE_FORWARD, code)
        else:
            inputs = [
                t.detach().clone().requires_grad_() for t in (query, key, value_tensor)
            ]
            output, code = run_and_get_code(
                torch.compile(
                    lambda q, k, v: flex_attention(
                        q, k, v, scale=0.125, kernel_options={"BACKEND": "FLYDSL"}
                    ),
                    fullgraph=True,
                ),
                *inputs,
            )
            self.assertIn(_FUSED_FORWARD, "\n".join(code))
        # Only the fused backward repeats the forward's rounding of logits
        # near 1e11, which keeps P <= 1; the split one runs moderate logits.
        # Single-row queries take the fused backward regardless.
        extreme = value >= 1024
        with _fused_backward() if extreme else contextlib.nullcontext():
            _, backward_code = run_and_get_code(lambda: output.sum().backward())
        self.assertIn(
            _FUSED_BACKWARD if extreme or seq == 1 else "build_split_bwd_dq",
            "\n".join(backward_code),
        )

        reference_inputs = [
            t.detach().double().requires_grad_() for t in (query, key, value_tensor)
        ]
        q64, k64, v64 = reference_inputs
        reference = ((q64 @ k64.transpose(-2, -1)) * 0.125).softmax(-1) @ v64
        reference.sum().backward()
        self.assertEqual(output.double(), reference, atol=0, rtol=0.01)
        grads = [t.grad.double() for t in inputs]
        for grad in grads:
            self.assertTrue(grad.isfinite().all())
        for grad, reference_input in zip(grads[:2], reference_inputs[:2]):
            self.assertEqual(grad, reference_input.grad, atol=1e-6, rtol=0)
        # A float32 log2 LSE near 1e11 cannot hold log2(Sk), so P is only exact
        # at one key or at moderate logits, and there within half an LSE ulp.
        if seq == 1 or value < 1024:
            log2_lse = value * value * query.size(-1) * 0.125 * math.log2(math.e)
            ulp = 2.0 ** (math.floor(math.log2(log2_lse)) - 23)
            rtol = 0.01 if seq == 1 else 0.01 + 2 ** (ulp / 2) - 1
            self.assertEqual(grads[2], reference_inputs[2].grad, atol=0, rtol=rtol)

    @parametrize(
        *_paired(
            ("shape", ["mha", "gqa", "cross"]),
            ("mod_name", ["none", "alibi", "softcap"]),
            ("causal", [False, True]),
        )
    )
    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_backward_grad_logsumexp(self, device, shape, causal, mod_name):
        self._require_runtime()
        query, key, value = _make_qkv(
            device=device, seq_q=256, seed=61, **_SCORE_MOD_SHAPES.get(shape, {})
        )
        seq_q, seq_kv = query.size(2), key.size(2)
        block_mask = _bottom_right_mask(seq_q, seq_kv, device) if causal else None
        self._compare_backward(
            query,
            key,
            value,
            block_mask=block_mask,
            dq_accum_fp32=True,
            score_mod=None
            if mod_name == "none"
            else _runtime_score_mod(mod_name, device, heads=query.size(1), seq=seq_kv),
            grad_lse=True,
        )

    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_backward_grad_logsumexp_empty_rows(self, device):
        self._require_runtime()
        query, key, value = _make_qkv(device=device, seq_q=256, seed=62)
        block_mask = create_block_mask(
            lambda b, h, q_idx, kv_idx: (q_idx >= 64) & (q_idx >= kv_idx),
            1,
            1,
            256,
            256,
            device=device,
        )
        # Empty rows have a -inf LSE, but the LSE gradient stays finite.
        grads = self._compare_backward(
            query, key, value, block_mask=block_mask, dq_accum_fp32=True, grad_lse=True
        )
        for grad in grads:
            self.assertTrue(grad.isfinite().all())
        self.assertEqual(grads[0][:, :, :64], torch.zeros_like(grads[0][:, :, :64]))

    @torch._inductor.config.patch({"fx_graph_cache": False})
    def test_gfx950_captured_tensor_gradient_falls_back_to_triton(self, device):
        self._require_runtime()
        query, key, value = _make_qkv(device=device, seq_q=256, seed=58)
        query.requires_grad_()
        bias = torch.randn(1, 2, 256, 256, device=device, requires_grad=True)
        compiled = torch.compile(
            lambda q, k, v: flex_attention(
                q,
                k,
                v,
                score_mod=lambda score, b, h, q_idx, kv_idx: score
                + bias[b, h, q_idx, kv_idx],
                kernel_options={"BACKEND": "FLYDSL"},
            ),
            fullgraph=True,
        )
        counters.clear()
        output, forward_code = run_and_get_code(compiled, query, key, value)
        _, backward_code = run_and_get_code(lambda: output.sum().backward())
        self.assertIn(_FUSED_FORWARD, "\n".join(forward_code))
        self.assertEqual(counters["inductor"]["flydsl_flex_bwd_fallback"], 1)
        self.assertIn("flex_attention_backward", "\n".join(backward_code))
        self.assertNotIn(_FUSED_BACKWARD, "\n".join(backward_code))
        reference_inputs = [
            tensor.detach().clone().requires_grad_() for tensor in (query, key, value)
        ]
        reference_bias = bias.detach().clone().requires_grad_()
        reference = torch.compile(
            lambda q, k, v: flex_attention(
                q,
                k,
                v,
                score_mod=lambda score, b, h, q_idx, kv_idx: score
                + reference_bias[b, h, q_idx, kv_idx],
                kernel_options={"BACKEND": "TRITON"},
            ),
            fullgraph=True,
        )(*reference_inputs)
        reference.sum().backward()
        self.assertEqual(bias.grad, reference_bias.grad, atol=0.04, rtol=0.03)
        self.assertEqual(query.grad, reference_inputs[0].grad, atol=0.04, rtol=0.03)


instantiate_device_type_tests(TestFlyDSLFlexAttention, globals(), only_for=("cuda",))
instantiate_parametrized_tests(TestFlyDSLFlexAttentionConfig)
instantiate_parametrized_tests(TestFlyDSLFlexAttentionLowering)
instantiate_parametrized_tests(TestFlyDSLFlexModCodegen)


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    run_tests()
