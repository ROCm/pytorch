"""Compare disabled and automatic two-pass cumsum on AMD Instinct MI355X."""

from triton.testing import do_bench_cudagraph

import torch
from torch._inductor import config
from torch._inductor.utils import run_and_get_code


def benchmark(rows, width, dtype, stride, expect_two_pass):
    storage = torch.randint(-8, 8, (rows, width * stride), device="cuda")
    x = storage.to(dtype)[:, ::stride]
    output_dtype = torch.float32 if dtype.is_floating_point else torch.int64

    def fn(x):
        return x.cumsum(-1, dtype=output_dtype)

    reference = fn(x)
    times = []
    for setting in (False, None):
        with config.patch(
            {"triton.amd_two_pass_scan": setting, "fx_graph_cache": False}
        ):
            compiled = torch.compile(fn, fullgraph=True, dynamic=False)
            actual, source = run_and_get_code(compiled, x)
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            two_pass = any("j < chunk" in module for module in source)
            if not source or two_pass != (setting is None and expect_two_pass):
                raise RuntimeError(
                    f"Unexpected cumsum kernel for {x.shape}, {dtype}, {setting=}"
                )
            times.append(
                1000 * do_bench_cudagraph(lambda: compiled(x), return_mode="median")
            )
    stock, auto = times
    print(
        f"{rows:4} {width:7} {str(dtype):>14} {stride:6} "
        f"{stock:10.3f} {auto:10.3f} {stock / auto:7.2f}"
    )


if __name__ == "__main__":
    if torch.cuda.get_device_name() != "AMD Instinct MI355X":
        raise SystemExit("The automatic two-pass scan requires an AMD Instinct MI355X")
    torch.manual_seed(0)
    print("rows   width          dtype stride   stock_us    auto_us speedup")
    benchmark(8, 131073, torch.bfloat16, 1, False)
    benchmark(8, 131073, torch.int32, 1, True)
    benchmark(4, 131073, torch.int32, 2, True)
