"""Compare stock and full-block pointwise codegen on one visible ROCm GPU."""

import argparse
import csv
import itertools
import statistics
import sys
import time

import torch
from torch._inductor import config
from torch._inductor.utils import fresh_cache, run_and_get_code
from torch.nn import functional as F


def workloads():
    for op in ("elu_mul", "softshrink", "logsigmoid", "squared_hinge"):
        for size, dtype, layout in (
            (3997699, torch.bfloat16, "flat"),
            (5980161, torch.float16, "offset3"),
            (10223617, torch.float16, "flat"),
            (5980164, torch.bfloat16, "flat"),
            (10223617, torch.float32, "flat"),
            (3997699, torch.bfloat16, "stride3"),
        ):
            yield op, size, dtype, layout
    for op in ("swiglu", "cast_add", "absdiff", "sin_cos"):
        for dtype in (torch.bfloat16, torch.float16):
            yield op, 7340033, dtype, "flat"
    for op in (
        "absdiff",
        "softplus",
        "exact_gelu",
        "sin_cos",
        "hardswish",
        "hypot_like",
        "threshold_gate",
        "quadratic",
    ):
        yield op, 2097183, torch.float16, "flat"
    for op, layout in itertools.product(
        ("absdiff", "sin_cos", "quadratic"), ("offset1", "stride2", "stride3")
    ):
        yield op, 6291457, torch.bfloat16, layout
    for op in (
        "scalar_rsqrt",
        "scalar_lerp",
        "scalar_smooth",
        "scalar_sign",
        "scalar_bias_relu",
    ):
        yield op, 5242883, torch.bfloat16, "flat"
    yield "cast_add", 4608000, torch.float16, "flat"
    yield "scaled_gate", 16777217, torch.float32, "flat"


def operator(op, x, y, *scalars):
    a = x.float()
    b = y.float()
    if op == "cast_add":
        return a + b
    if op == "swiglu":
        value = F.silu(a) * b
    elif op == "scaled_gate":
        value = F.silu(a) * b * scalars[0]
    elif op == "elu_mul":
        value = F.elu(a) * b
    elif op == "softshrink":
        value = F.softshrink(a, 0.7) + b
    elif op == "logsigmoid":
        value = F.logsigmoid(a) * b
    elif op == "squared_hinge":
        value = (1 - a * b).relu().square()
    elif op == "absdiff":
        value = (a - b).abs() + a
    elif op == "softplus":
        value = F.softplus(a) * b
    elif op == "exact_gelu":
        value = F.gelu(a) * b
    elif op == "sin_cos":
        value = a.sin() + b.cos()
    elif op == "hardswish":
        value = F.hardswish(a) * b
    elif op == "hypot_like":
        value = (a.square() + b.square() + 1).sqrt()
    elif op == "threshold_gate":
        value = torch.where(a > 0, a * b, b)
    elif op == "quadratic":
        value = (a + b) * (a - b)
    elif op == "scalar_rsqrt":
        value = (a - scalars[0]) * torch.rsqrt(b.square() + 1)
    elif op == "scalar_lerp":
        value = a + (b - a) * scalars[0].sigmoid()
    elif op == "scalar_smooth":
        value = a / (1 + a.abs()) * b + scalars[0]
    elif op == "scalar_sign":
        value = torch.where(a > b, scalars[0], -scalars[0])
    elif op == "scalar_bias_relu":
        value = (a + b).relu() * scalars[0]
    else:
        raise ValueError(op)
    return value.to(x.dtype)


def inputs(op, size, dtype, layout, seed):
    torch.manual_seed(seed)
    offset = int(layout[-1]) if layout.startswith("offset") else 0
    stride = int(layout[-1]) if layout.startswith("stride") else 1

    def vector():
        return torch.randn(size * stride + offset, device="cuda", dtype=dtype)[
            offset::stride
        ]

    if op.startswith("scalar_"):
        return vector(), torch.randn((), device="cuda"), torch.randn((), device="cuda")
    if op == "scaled_gate":
        return vector(), vector(), torch.randn((), device="cuda")
    return vector(), vector()


def capture(fn, args, flush, warm):
    byte_views = [
        torch.empty(0, device="cuda", dtype=torch.uint8).set_(x.untyped_storage())
        for x in args
    ]
    events = [
        (
            torch.cuda.Event(enable_timing=True, external=True),
            torch.cuda.Event(enable_timing=True, external=True),
        )
        for _ in range(10)
    ]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for start, stop in events:
            flush.zero_()
            if warm:
                for view in byte_views:
                    view.add_(0)
            start.record()
            fn(*args)
            stop.record()
    graph.replay()
    torch.cuda.synchronize()
    return graph, events


def compare(case, max_tune, trial):
    op, _, dtype, _ = case
    args = inputs(*case, 2026)
    flush = torch.empty(256 << 20, device="cuda", dtype=torch.uint8)
    order = [False, True] if trial % 2 == 0 else [True, False]
    arms = {}
    meta = {}

    def fn(*xs):
        return operator(op, *xs)

    for enabled in order:
        for x, initial in zip(args, inputs(*case, 2026)):
            x.copy_(initial)
        torch.compiler.reset()
        with (
            fresh_cache(),
            config.patch(
                {
                    "triton.split_pointwise_tail": enabled,
                    "max_autotune": False,
                    "max_autotune_pointwise": max_tune,
                    "triton.cudagraphs": False,
                    "fx_graph_cache": False,
                    "autotune_local_cache": False,
                    "autotune_remote_cache": False,
                }
            ),
        ):
            compiled = torch.compile(fn, fullgraph=True, dynamic=False)
            start = time.perf_counter()
            _, code = run_and_get_code(compiled, *args)
            torch.cuda.synchronize()
            first_ms = 1000 * (time.perf_counter() - start)
            meta[enabled] = first_ms, any("if FULL_BLOCK:" in src for src in code)
            tol = {torch.float16: 0.002, torch.bfloat16: 0.02}.get(dtype, 1e-5)
            for seed in (2026, 1701, 2027):
                for x, fresh in zip(args, inputs(*case, seed)):
                    x.copy_(fresh)
                torch.testing.assert_close(
                    compiled(*args), fn(*args), rtol=tol, atol=tol
                )
            arms[enabled] = {
                cache: capture(compiled, args, flush, cache == "warm")
                for cache in ("warm", "cold")
            }

    if meta[False][1]:
        raise RuntimeError("The disabled arm emitted the tail specialization")
    result = {
        "tail_active": meta[True][1],
        "off_first_ms": meta[False][0],
        "on_first_ms": meta[True][0],
    }
    for cache in ("warm", "cold"):
        samples = {False: [], True: []}
        for i in range(6):
            for enabled in order if i % 2 == 0 else reversed(order):
                graph, events = arms[enabled][cache]
                graph.replay()
                torch.cuda.synchronize()
                samples[enabled].append(
                    statistics.mean(a.elapsed_time(b) for a, b in events) * 1000
                )
        off, on = (statistics.median(samples[e]) for e in (False, True))
        result.update(
            {
                f"{cache}_off_us": off,
                f"{cache}_on_us": on,
                f"{cache}_speedup_pct": 100 * (off / on - 1),
            }
        )
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", choices=sorted({c[0] for c in workloads()}))
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--max-autotune-pointwise", action="store_true")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    if not torch.version.hip or not torch.cuda.is_available():
        parser.error("a ROCm-enabled PyTorch build and GPU are required")
    print(torch.cuda.get_device_properties(0), file=sys.stderr)
    writer = None
    for case in workloads():
        if args.op and case[0] != args.op:
            continue
        for trial in range(args.trials):
            row = dict(zip(("op", "elements", "dtype", "layout"), case))
            row.update(trial=trial, max_autotune_pointwise=args.max_autotune_pointwise)
            row.update(compare(case, args.max_autotune_pointwise, trial))
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
