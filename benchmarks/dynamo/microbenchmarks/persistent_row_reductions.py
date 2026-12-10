"""Compare stock and device-selected Triton kernels for row reductions."""

import argparse
from functools import partial

from triton.testing import do_bench_cudagraph

import torch


def shifted_softmax(x):
    return (x.float() * 0.125 + 1.0).softmax(-1)


def variance_and_mean(x):
    var, mean = torch.var_mean(x, dim=-1, correction=0, keepdim=True)
    return x.clamp(-var, var), mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", choices=("softmax", "var_mean"), default="softmax")
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--width", type=int, default=8192)
    args = parser.parse_args()

    torch.manual_seed(0)
    x = torch.randn(args.rows, args.width, device="cuda", dtype=torch.float32)
    fn = shifted_softmax if args.op == "softmax" else variance_and_mean
    expected = fn(x)
    print(torch.cuda.get_device_name())
    print("op,mode,rows,width,latency_us,speedup_vs_stock")
    key = "triton.resource_based_persistent_reductions"
    times = []
    for mode, options in (
        ("stock", {key: False}),
        ("automatic", {}),
        ("enabled", {key: True}),
    ):
        compiled = torch.compile(fn, fullgraph=True, dynamic=False, options=options)
        call = partial(compiled, x)
        torch.testing.assert_close(call(), expected)
        torch.cuda.synchronize()
        us = 1000 * do_bench_cudagraph(call, return_mode="median")
        times.append(us)
        print(f"{args.op},{mode},{args.rows},{args.width},{us:.2f},{times[0] / us:.3f}")


if __name__ == "__main__":
    main()
