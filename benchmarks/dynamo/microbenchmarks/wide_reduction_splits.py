"""Compare split policies on an underfilled softmax grid and a full-grid control."""

import argparse
from functools import partial

from triton.testing import do_bench_cudagraph

import torch


def softmax(x):
    return x.softmax(-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[8, 64])
    parser.add_argument("--width", type=int, default=65536)
    args = parser.parse_args()

    torch.manual_seed(0)
    print(torch.cuda.get_device_name())
    print("rows,width,stock_us,wide_splits_us,speedup")
    for rows in args.rows:
        x = torch.randn(rows, args.width, device="cuda", dtype=torch.float32)
        expected = softmax(x)
        times = []
        for enabled in (False, True):
            compiled = torch.compile(
                softmax,
                fullgraph=True,
                dynamic=False,
                options={"triton.wide_reduction_splits": enabled},
            )
            call = partial(compiled, x)
            torch.testing.assert_close(call(), expected)
            torch.cuda.synchronize()
            times.append(1000 * do_bench_cudagraph(call, return_mode="median"))
        stock, wide = times
        print(f"{rows},{args.width},{stock:.2f},{wide:.2f},{stock / wide:.3f}")


if __name__ == "__main__":
    main()
