"""Compare disabled and automatic masked-gather indexing on AMD Instinct MI355X."""

from triton.testing import do_bench_cudagraph

import torch
from torch._inductor import config


def benchmark(rows, width, expect_direct):
    period = (rows - 1) * width + 17
    table = torch.randint(-8, 8, (period,), device="cuda").float()
    index = torch.randint(-period, period + 1, (rows, width), device="cuda")

    def fn(table, index):
        mask = (index >= 0) & (index < period)
        values = torch.ops.aten._unsafe_masked_index(table, mask, [index % period], 0)
        return values.sum(-1)

    reference = fn(table, index)
    times = []
    for setting in (False, None):
        direct = []

        def inspect_graph(graph):
            for load in graph.find_nodes(
                op="call_function", target=torch.ops.aten._unsafe_masked_index.default
            ):
                direct.append(load.args[2][0].op == "placeholder")

        torch.compiler.reset()
        with config.patch(
            simplify_masked_index_remainder=setting,
            post_grad_custom_post_pass=inspect_graph,
            fx_graph_cache=False,
        ):
            compiled = torch.compile(fn, fullgraph=True, dynamic=False)
            torch.testing.assert_close(
                compiled(table, index), reference, rtol=0, atol=0
            )
            expected = setting is None and expect_direct
            if direct != [expected]:
                raise RuntimeError(
                    f"Expected direct indexing {expected}, observed {direct}"
                )
            times.append(
                1000
                * do_bench_cudagraph(
                    lambda: compiled(table, index), return_mode="median"
                )
            )
    stock, auto = times
    print(f"{rows:4} {width:7} {stock:10.3f} {auto:10.3f} {stock / auto:7.2f}")


if __name__ == "__main__":
    if torch.cuda.get_device_name() != "AMD Instinct MI355X":
        raise SystemExit(
            "The automatic masked-index policy requires an AMD Instinct MI355X"
        )
    torch.manual_seed(0)
    print("rows   width   stock_us    auto_us speedup")
    benchmark(127, 1024, False)
    benchmark(32, 4097, True)
    benchmark(16, 32769, True)
